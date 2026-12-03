"""The four distillation stages.

Ordering matters and the dependencies are real:

  1. `DecoderStage` -- tiny decoder <- teacher VAE decoder. Independent.
  2. `TextStage`    -- tiny text tower <- CLIP text tower. Independent.
  3. `UNetStage`    -- one-step student <- teacher, with expression moved into
                       the FiLM path. Needs stage 2's text embeddings to be the
                       ones it conditions on, or it learns against a context
                       distribution it will never see at run time.
  4. `FlowStage`    -- in-between generator. Needs stages 1 and 3, because its
                       training pairs are decoded keyframes.

Every stage exposes `step()` returning a metrics dict and `fit(n)`, so they
compose into the CLI and are individually testable.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..config import AvatarConfig, get_config
from ..models.flow_warp import FlowWarpNet, apply_warp
from ..models.text_encoder import TinyTextEncoder
from ..models.tiny_decoder import TinyDecoder
from ..models.tiny_unet import TinyUNet
from .data import ControlPromptSampler, controls_to_tensor
from .discriminator import LatentDiscriminator
from .losses import (charbonnier, cosine_token_loss, dmd_loss, fake_score_loss,
                     flow_smoothness, gradient_loss, hinge_d_loss, hinge_g_loss,
                     multiscale_l1)
from .schedule import NoiseSchedule
from .teacher import Teacher


def _resize_latent(x: torch.Tensor, size: int) -> torch.Tensor:
    """Match a teacher latent to the student's latent grid.

    SD's VAE is f8 at 512px, so its latents are 64x64 while the balanced
    student works at 32x32. Bilinear resizing a latent is lossy in a way that
    resizing an image is not -- latent channels are not spatially smooth -- so
    prefer configuring the student's `latent_size` to the teacher's and
    changing the output resolution instead. This exists for the cases where
    you cannot.
    """
    if x.shape[-1] == size:
        return x
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)


@dataclass
class StageConfig:
    lr: float = 1e-4
    batch_size: int = 4
    device: str = "cuda"
    dtype: torch.dtype = torch.float32   # train in fp32, export in fp16
    grad_clip: float = 1.0
    log_every: int = 50


# --------------------------------------------------------------------------
# Stage 1: decoder
# --------------------------------------------------------------------------

class DecoderStage:
    """Tiny decoder <- teacher VAE decoder, on teacher-sampled latents."""

    def __init__(self, teacher: Teacher, cfg: AvatarConfig | None = None,
                 sc: StageConfig | None = None, student: TinyDecoder | None = None):
        self.cfg = cfg = cfg or get_config()
        self.sc = sc = sc or StageConfig()
        self.teacher = teacher
        self.student = (student or TinyDecoder(cfg.decoder)).to(sc.device, sc.dtype).train()
        self.opt = torch.optim.AdamW(self.student.parameters(), lr=sc.lr, weight_decay=0.0)
        self.sampler = ControlPromptSampler(spec=cfg.control)
        self.steps = 0

    def step(self) -> dict[str, float]:
        batch = self.sampler.batch(self.sc.batch_size)
        with torch.no_grad():
            ctx = self.teacher.encode_text([b.teacher_prompt_next for b in batch])
            latent = self.teacher.sample_x0(ctx, steps=4)
            target = self.teacher.decode(latent).to(self.sc.dtype)
            latent_s = _resize_latent(latent, self.cfg.unet.latent_size).to(self.sc.dtype)
            if target.shape[-1] != self.cfg.image_size:
                target = F.interpolate(target, size=(self.cfg.image_size,) * 2,
                                       mode="bilinear", align_corners=False)

        pred = self.student(latent_s)
        l_pix = multiscale_l1(pred, target)
        l_grad = gradient_loss(pred, target)
        loss = l_pix + 0.5 * l_grad

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.student.parameters(), self.sc.grad_clip)
        self.opt.step()
        self.steps += 1
        return {"loss": float(loss.detach()), "l1": float(l_pix.detach()),
                "grad": float(l_grad.detach())}

    def fit(self, n: int) -> list[dict[str, float]]:
        return [self.step() for _ in range(n)]


# --------------------------------------------------------------------------
# Stage 2: text encoder
# --------------------------------------------------------------------------

class TextStage:
    """Tiny text tower <- CLIP text tower, per-token.

    The student is narrower than the teacher (384 vs 768), so the loss is
    computed through a learned projection that is thrown away afterwards --
    only the tower ships.
    """

    def __init__(self, teacher: Teacher, cfg: AvatarConfig | None = None,
                 sc: StageConfig | None = None, tokenizer=None,
                 student: TinyTextEncoder | None = None):
        self.cfg = cfg = cfg or get_config()
        self.sc = sc = sc or StageConfig()
        self.teacher = teacher
        self.tokenizer = tokenizer or getattr(teacher, "tokenizer", None)
        self.student = (student or TinyTextEncoder(cfg.text)).to(sc.device, sc.dtype).train()
        self.proj = torch.nn.Linear(cfg.text.width, teacher.ctx_dim).to(sc.device, sc.dtype)
        self.opt = torch.optim.AdamW(
            list(self.student.parameters()) + list(self.proj.parameters()), lr=sc.lr)
        self.sampler = ControlPromptSampler(spec=cfg.control)
        self.steps = 0

    def _tokenize(self, prompts: list[str]) -> torch.Tensor:
        if self.tokenizer is not None:
            tok = self.tokenizer(prompts, padding="max_length", max_length=self.cfg.text.max_len,
                                 truncation=True, return_tensors="pt")
            return tok.input_ids.to(self.sc.device)
        # Deterministic fallback so the stage runs against SyntheticTeacher.
        return torch.tensor(
            [[hash((p, i)) % self.cfg.text.vocab_size for i in range(self.cfg.text.max_len)]
             for p in prompts], device=self.sc.device)

    def step(self) -> dict[str, float]:
        batch = self.sampler.batch(self.sc.batch_size)
        prompts = [b.student_prompt for b in batch]
        with torch.no_grad():
            target = self.teacher.encode_text(prompts).to(self.sc.dtype)
        out = self.proj(self.student(self._tokenize(prompts)))
        loss = cosine_token_loss(out, target)

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.student.parameters(), self.sc.grad_clip)
        self.opt.step()
        self.steps += 1
        cos = float(F.cosine_similarity(out, target, dim=-1).mean())
        return {"loss": float(loss), "cos": cos}

    def fit(self, n: int) -> list[dict[str, float]]:
        return [self.step() for _ in range(n)]


# --------------------------------------------------------------------------
# Stage 3: the one-step UNet
# --------------------------------------------------------------------------

@dataclass
class UNetStageConfig(StageConfig):
    lr: float = 5e-5
    d_lr: float = 2e-4
    #: Regression warmup. Pure DMD from random init diverges; a short period of
    #: plain teacher-output regression gets the student into the right basin.
    warmup_steps: int = 500
    w_regress: float = 1.0
    #: Regression is scaffolding: it gets the student into the right basin,
    #: then fights DMD for sharpness. Decay it once DMD is live.
    regress_after_warmup: float = 0.1
    w_dmd: float = 1.0
    w_adv: float = 0.1
    r1_every: int = 16
    r1_gamma: float = 0.01
    critic_steps: int = 1
    teacher_steps: int = 4


class UNetStage:
    """One-step student <- teacher, via regression + DMD + adversarial.

    Three terms, each covering a different failure of the others:

    * **regression** onto a multi-step teacher sample is stable and gets
      structure right, but mode-averages into blur;
    * **DMD** fixes the blur by matching distributions rather than samples,
      but is unstable from scratch;
    * **adversarial** (latent-space, prompt-conditioned) sharpens high
      frequencies and punishes prompt mismatch.

    The student also learns the two things the teacher cannot express: the
    FiLM control path (expression stripped out of the prompt by the sampler)
    and `prev_latent` temporal conditioning.
    """

    def __init__(self, teacher: Teacher, cfg: AvatarConfig | None = None,
                 sc: UNetStageConfig | None = None,
                 student: TinyUNet | None = None,
                 text_student: TinyTextEncoder | None = None):
        self.cfg = cfg = cfg or get_config()
        self.sc = sc = sc or UNetStageConfig()
        self.teacher = teacher
        dev, dt = sc.device, sc.dtype

        self.student = (student or TinyUNet(cfg.unet)).to(dev, dt).train()
        # Critic: a copy of the student architecture used as an eps-predictor
        # for the student's own output distribution.
        self.fake_score = copy.deepcopy(self.student).to(dev, dt).train()
        self.disc = LatentDiscriminator(cfg.unet.latent_ch, cfg.unet.ctx_dim).to(dev, dt).train()

        self.opt_g = torch.optim.AdamW(self.student.parameters(), lr=sc.lr, betas=(0.9, 0.99))
        self.opt_c = torch.optim.AdamW(self.fake_score.parameters(), lr=sc.lr, betas=(0.9, 0.99))
        self.opt_d = torch.optim.AdamW(self.disc.parameters(), lr=sc.d_lr, betas=(0.5, 0.99))

        self.schedule = NoiseSchedule(device=dev)
        self.sampler = ControlPromptSampler(spec=cfg.control)
        # Context projection: the teacher's 768-d embedding has to be mapped
        # into the student's 384-d context space. Replaced by the distilled
        # text tower once stage 2 has run.
        self.text_student = text_student
        self.ctx_adapter = torch.nn.Linear(teacher.ctx_dim, cfg.unet.ctx_dim).to(dev, dt)
        self.opt_g.add_param_group({"params": self.ctx_adapter.parameters()})
        self.steps = 0

    # -- helpers ------------------------------------------------------------

    def _student_ctx(self, teacher_ctx: torch.Tensor) -> torch.Tensor:
        return self.ctx_adapter(teacher_ctx)

    def _score_fn(self, module: torch.nn.Module, prev: torch.Tensor,
                  control: torch.Tensor, ctx: torch.Tensor):
        """Adapt a TinyUNet (which predicts x0) into an eps-predictor."""
        def fn(x_t: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
            x0 = module(x_t, prev, t.to(x_t.dtype), control, c)
            return self.schedule.x0_to_eps(x_t, x0, t)
        return fn

    def _teacher_score(self, prompts_ctx: torch.Tensor, size: int):
        def fn(x_t: torch.Tensor, t: torch.Tensor, _c: torch.Tensor) -> torch.Tensor:
            # The teacher works at its own latent size; go there and back.
            xt_t = _resize_latent(x_t, self.teacher.latent_size).to(prompts_ctx.dtype)
            eps = self.teacher.eps(xt_t, t, prompts_ctx)
            return _resize_latent(eps.float(), size).to(x_t.dtype)
        return fn

    # -- one step -----------------------------------------------------------

    def step(self) -> dict[str, float]:
        sc, cfg = self.sc, self.cfg
        size = cfg.unet.latent_size
        batch = self.sampler.batch(sc.batch_size)
        dev, dt = sc.device, sc.dtype

        with torch.no_grad():
            ctx_prev_t = self.teacher.encode_text([b.teacher_prompt_prev for b in batch])
            ctx_next_t = self.teacher.encode_text([b.teacher_prompt_next for b in batch])
            # Identity-only context: what the student actually gets.
            ctx_student_t = self.teacher.encode_text([b.student_prompt for b in batch])
            prev_latent = _resize_latent(
                self.teacher.sample_x0(ctx_prev_t, steps=sc.teacher_steps), size).to(dt)
            target = _resize_latent(
                self.teacher.sample_x0(ctx_next_t, steps=sc.teacher_steps), size).to(dt)

        ctx_s = self._student_ctx(ctx_student_t.to(dt))
        c_next = controls_to_tensor(batch, "next", dev, dt)
        noise = torch.randn(sc.batch_size, cfg.unet.latent_ch, size, size, device=dev, dtype=dt)
        t_one = torch.full((sc.batch_size,), 999.0, device=dev, dtype=dt)

        x0_hat = self.student(noise, prev_latent, t_one, c_next, ctx_s)

        metrics: dict[str, float] = {}
        loss = torch.zeros((), device=dev, dtype=dt)

        w_reg = sc.w_regress if self.steps < sc.warmup_steps else sc.regress_after_warmup
        l_reg = charbonnier(x0_hat, target)
        loss = loss + w_reg * l_reg
        metrics["regress"] = float(l_reg.detach())
        metrics["w_regress"] = w_reg

        if self.steps >= sc.warmup_steps:
            l_dmd, dmd_m = dmd_loss(
                x0_hat,
                real_score=self._teacher_score(ctx_next_t, size),
                fake_score=self._score_fn(self.fake_score, prev_latent, c_next, ctx_s),
                ctx=ctx_s,
                schedule=self.schedule,
            )
            loss = loss + sc.w_dmd * l_dmd
            metrics["dmd"] = float(l_dmd.detach())
            metrics.update(dmd_m)

            l_adv = hinge_g_loss(self.disc(x0_hat, ctx_s))
            loss = loss + sc.w_adv * l_adv
            metrics["adv_g"] = float(l_adv.detach())

        self.opt_g.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.student.parameters(), sc.grad_clip)
        self.opt_g.step()
        metrics["loss_g"] = float(loss.detach())

        if self.steps >= sc.warmup_steps:
            # The critic and discriminator must not backprop into the context
            # adapter -- it belongs to the generator, whose graph has already
            # been freed by the step above. Detaching also keeps them from
            # steering the shared conditioning toward whatever makes their own
            # job easier.
            ctx_d = ctx_s.detach()

            # Critic: track the student's current output distribution.
            for _ in range(sc.critic_steps):
                l_c = fake_score_loss(
                    self._score_fn(self.fake_score, prev_latent, c_next, ctx_d),
                    x0_hat, ctx_d, self.schedule)
                self.opt_c.zero_grad(set_to_none=True)
                l_c.backward()
                self.opt_c.step()
            metrics["critic"] = float(l_c.detach())

            # Discriminator.
            d_real = self.disc(target, ctx_d)
            d_fake = self.disc(x0_hat.detach(), ctx_d)
            l_d = hinge_d_loss(d_real, d_fake)
            if self.steps % sc.r1_every == 0:
                l_d = l_d + sc.r1_gamma * self.disc.r1_penalty(target, ctx_d)
            self.opt_d.zero_grad(set_to_none=True)
            l_d.backward()
            self.opt_d.step()
            metrics["adv_d"] = float(l_d.detach())

        self.steps += 1
        return metrics

    def fit(self, n: int) -> list[dict[str, float]]:
        return [self.step() for _ in range(n)]


# --------------------------------------------------------------------------
# Stage 4: flow / in-between generator
# --------------------------------------------------------------------------

@dataclass
class FlowStageConfig(StageConfig):
    lr: float = 2e-4
    w_photo: float = 1.0
    w_smooth: float = 0.08
    w_mask: float = 0.01
    pair_gap_hz: float = 12.0


class FlowStage:
    """Train the in-between generator to reconstruct an intermediate frame.

    Supervision is self-generated: run the trained keyframe pipeline at control
    vectors `c0` and `c1`, then at an interpolated `c_mid`, and require the
    flow net to turn frame(c0) into frame(c_mid). This bootstraps without video
    data, and the same loop accepts real video pairs by replacing
    `_make_triplet` -- which is the better option when you have footage of the
    actual character, because self-supervision can only reproduce motion the
    keyframe model already knows how to draw.

    The mask penalty is what stops the trivial solution: without it the net
    sets mask=0 everywhere and lets the RGB residual head paint the frame
    directly, which is just a tiny unconditional generator and generalises
    terribly.
    """

    def __init__(self, unet: TinyUNet, decoder: TinyDecoder,
                 cfg: AvatarConfig | None = None, sc: FlowStageConfig | None = None,
                 student: FlowWarpNet | None = None):
        self.cfg = cfg = cfg or get_config()
        self.sc = sc = sc or FlowStageConfig()
        dev, dt = sc.device, sc.dtype
        self.unet = unet.to(dev, dt).eval().requires_grad_(False)
        self.decoder = decoder.to(dev, dt).eval().requires_grad_(False)
        self.student = (student or FlowWarpNet(cfg.flow)).to(dev, dt).train()
        self.opt = torch.optim.AdamW(self.student.parameters(), lr=sc.lr)
        self.sampler = ControlPromptSampler(spec=cfg.control)
        self.steps = 0
        self._degenerate: bool | None = None

    @torch.no_grad()
    def _make_triplet(self, batch) -> tuple[torch.Tensor, ...]:
        sc, cfg = self.sc, self.cfg
        dev, dt = sc.device, sc.dtype
        size = cfg.unet.latent_size
        n = len(batch)
        c0 = controls_to_tensor(batch, "prev", dev, dt)
        c1 = controls_to_tensor(batch, "next", dev, dt)
        phase = torch.rand(n, device=dev, dtype=dt)
        c_mid = c0 + (c1 - c0) * phase[:, None]

        noise = torch.randn(n, cfg.unet.latent_ch, size, size, device=dev, dtype=dt)
        zeros = torch.zeros_like(noise)
        ctx = torch.zeros(n, cfg.text.max_len, cfg.unet.ctx_dim, device=dev, dtype=dt)
        t = torch.full((n,), 999.0, device=dev, dtype=dt)

        lat0 = self.unet(noise, zeros, t, c0, ctx)
        rgb0 = self.decoder(lat0)
        # Same noise and same prev: the only thing that differs is control, so
        # the difference between the two frames is motion, not resampling.
        lat_mid = self.unet(noise, lat0, t, c_mid, ctx)
        rgb_mid = self.decoder(lat_mid)
        return lat0, rgb0, rgb_mid, c0, c_mid, phase

    def step(self) -> dict[str, float]:
        sc = self.sc
        batch = self.sampler.batch(sc.batch_size)
        lat0, rgb0, rgb_target, c0, c_mid, phase = self._make_triplet(batch)

        # Guard against a degenerate source. An untrained keyframe model (whose
        # output conv is zero-initialised) emits the same frame for every
        # control vector, so source and target are identical, the identity-init
        # flow net already scores a perfect loss, and training silently
        # produces a net that does nothing. Fail loudly instead.
        if self._degenerate is None:
            self._degenerate = float((rgb_target - rgb0).abs().mean()) < 1e-6
            if self._degenerate:
                raise RuntimeError(
                    "FlowStage: source and target frames are identical, so there "
                    "is no motion to learn. The keyframe UNet/decoder must be "
                    "trained (stages 1 and 3) before the flow stage runs."
                )

        flow, mask, residual = self.student(lat0, c0, c_mid, phase)
        pred = apply_warp(rgb0, flow, mask, residual)

        l_photo = multiscale_l1(pred, rgb_target) + 0.5 * gradient_loss(pred, rgb_target)
        l_smooth = flow_smoothness(flow, rgb0)
        # Push the blend toward using the warp, not the residual.
        l_mask = (1.0 - mask).mean()
        loss = sc.w_photo * l_photo + sc.w_smooth * l_smooth + sc.w_mask * l_mask

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.student.parameters(), sc.grad_clip)
        self.opt.step()
        self.steps += 1
        return {
            "loss": float(loss), "photo": float(l_photo), "smooth": float(l_smooth),
            "mask_mean": float(mask.mean()), "flow_px": float(flow.abs().mean()),
        }

    def fit(self, n: int) -> list[dict[str, float]]:
        return [self.step() for _ in range(n)]
