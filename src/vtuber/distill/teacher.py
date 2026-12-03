"""Teacher wrappers.

`DiffusersTeacher` is the real thing: SD-Turbo (or SD 1.5) supplying text
embeddings, an eps-prediction score function, multi-step x0 targets, and VAE
decodes to distil the tiny decoder against.

`SyntheticTeacher` is a deliberately small random-weight stand-in with the
same interface. It exists so the whole pipeline -- every stage, the CLI, the
metric logging -- is runnable and testable without a multi-gigabyte download,
and so CI can assert that losses actually descend. It teaches nothing useful
about images; it is a harness, and `is_synthetic` marks it so no report can
accidentally present its output as a real result.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn as nn

from ..config import AvatarConfig, get_config
from .schedule import NoiseSchedule


class Teacher(Protocol):
    is_synthetic: bool
    ctx_dim: int
    latent_ch: int
    latent_size: int

    def encode_text(self, prompts: list[str]) -> torch.Tensor: ...
    def eps(self, x_t: torch.Tensor, t: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor: ...
    def sample_x0(self, ctx: torch.Tensor, steps: int) -> torch.Tensor: ...
    def decode(self, latent: torch.Tensor) -> torch.Tensor: ...


# --------------------------------------------------------------------------

class DiffusersTeacher:
    """Stable Diffusion teacher via `diffusers`.

    Guidance is applied inside `eps()` so the student sees CFG-ed targets and
    never needs to run guidance itself -- that alone halves the student's
    inference cost relative to a naive port.
    """

    is_synthetic = False

    def __init__(self, model_id: str = "stabilityai/sd-turbo",
                 device="cuda", dtype=torch.float16, guidance: float = 1.0):
        from diffusers import AutoencoderKL, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        self.device, self.dtype, self.guidance = torch.device(device), dtype, guidance
        self.tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
        self.text = CLIPTextModel.from_pretrained(
            model_id, subfolder="text_encoder", torch_dtype=dtype).to(device).eval()
        self.unet = UNet2DConditionModel.from_pretrained(
            model_id, subfolder="unet", torch_dtype=dtype).to(device).eval()
        self.vae = AutoencoderKL.from_pretrained(
            model_id, subfolder="vae", torch_dtype=dtype).to(device).eval()
        for m in (self.text, self.unet, self.vae):
            m.requires_grad_(False)
        self.schedule = NoiseSchedule(device=device)
        self.ctx_dim = self.text.config.hidden_size
        self.latent_ch = self.unet.config.in_channels
        self.latent_size = 64
        self._empty: torch.Tensor | None = None

    @torch.no_grad()
    def encode_text(self, prompts: list[str]) -> torch.Tensor:
        tok = self.tokenizer(prompts, padding="max_length", max_length=77,
                             truncation=True, return_tensors="pt").to(self.device)
        return self.text(tok.input_ids)[0]

    @torch.no_grad()
    def eps(self, x_t: torch.Tensor, t: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        out = self.unet(x_t, t, encoder_hidden_states=ctx).sample
        if self.guidance <= 1.0:
            return out
        if self._empty is None or self._empty.shape[0] != ctx.shape[0]:
            self._empty = self.encode_text([""] * ctx.shape[0])
        uncond = self.unet(x_t, t, encoder_hidden_states=self._empty).sample
        return uncond + self.guidance * (out - uncond)

    @torch.no_grad()
    def sample_x0(self, ctx: torch.Tensor, steps: int = 4) -> torch.Tensor:
        """Multi-step DDIM sample, used as the regression target."""
        b = ctx.shape[0]
        x = torch.randn(b, self.latent_ch, self.latent_size, self.latent_size,
                        device=self.device, dtype=self.dtype)
        ts = torch.linspace(999, 0, steps + 1, device=self.device).long()
        for i in range(steps):
            t = ts[i].expand(b)
            e = self.eps(x, t, ctx)
            x0 = self.schedule.eps_to_x0(x, e, t)
            if i < steps - 1:
                t_next = ts[i + 1].expand(b)
                x = self.schedule.add_noise(x0, torch.randn_like(x), t_next)
            else:
                x = x0
        return x

    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.vae.decode(latent / self.vae.config.scaling_factor).sample.clamp(-1, 1)


# --------------------------------------------------------------------------

class _ToyUNet(nn.Module):
    """Small eps-predictor. Random weights: a harness, not a model."""

    def __init__(self, ch: int, ctx_dim: int, width: int = 64):
        super().__init__()
        self.t_emb = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
        self.ctx_proj = nn.Linear(ctx_dim, width)
        self.net = nn.Sequential(
            nn.Conv2d(ch, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, ch, 3, padding=1),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        cond = self.t_emb(t.float().view(-1, 1) / 1000.0) + self.ctx_proj(ctx.mean(1))
        h = self.net[0](x) + cond[:, :, None, None]
        for layer in self.net[1:]:
            h = layer(h)
        return h


@dataclass
class SyntheticTeacher:
    """Interface-compatible stand-in with no pretrained knowledge."""

    cfg: AvatarConfig = None
    device: str = "cuda"
    dtype: torch.dtype = torch.float32
    seed: int = 1234
    is_synthetic: bool = True
    #: Make `sample_x0` a deterministic function of the prompt embedding.
    #: With random per-call noise the target is pure noise and the regression
    #: loss can only ever reach E|N(0,1)| ~= 0.798 -- correct, but it proves
    #: nothing about whether the student *can* learn. Seeding from the context
    #: gives a fixed prompt->latent map, so a descending loss is real evidence
    #: that the FiLM control path and text conditioning are wired up.
    deterministic: bool = True

    def __post_init__(self) -> None:
        self.cfg = self.cfg or get_config()
        torch.manual_seed(self.seed)
        self.ctx_dim = 768
        self.latent_ch = self.cfg.unet.latent_ch
        self.latent_size = self.cfg.unet.latent_size
        self.schedule = NoiseSchedule(device=self.device)
        self._unet = _ToyUNet(self.latent_ch, self.ctx_dim).to(self.device, self.dtype).eval()
        self._dec = nn.Sequential(
            nn.Conv2d(self.latent_ch, 32, 3, padding=1), nn.SiLU(),
            nn.Upsample(scale_factor=8, mode="nearest"),
            nn.Conv2d(32, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 3, 3, padding=1), nn.Tanh(),
        ).to(self.device, self.dtype).eval()
        self._emb = nn.Embedding(4096, self.ctx_dim).to(self.device, self.dtype)
        for m in (self._unet, self._dec, self._emb):
            m.requires_grad_(False)

    @torch.no_grad()
    def encode_text(self, prompts: list[str]) -> torch.Tensor:
        ids = torch.tensor(
            [[hash((p, i)) % 4096 for i in range(77)] for p in prompts],
            device=self.device,
        )
        return self._emb(ids)

    @torch.no_grad()
    def eps(self, x_t, t, ctx):
        return self._unet(x_t, t, ctx)

    def _init_noise(self, ctx: torch.Tensor) -> torch.Tensor:
        b = ctx.shape[0]
        shape = (1, self.latent_ch, self.latent_size, self.latent_size)
        if not self.deterministic:
            return torch.randn(b, *shape[1:], device=self.device, dtype=self.dtype)
        rows = []
        for i in range(b):
            key = int(ctx[i].float().sum().abs().item() * 1e3) % (2 ** 31 - 1)
            g = torch.Generator(device=self.device).manual_seed(key)
            rows.append(torch.randn(shape, generator=g, device=self.device,
                                    dtype=self.dtype))
        return torch.cat(rows, dim=0)

    @torch.no_grad()
    def sample_x0(self, ctx: torch.Tensor, steps: int = 4) -> torch.Tensor:
        b = ctx.shape[0]
        x = self._init_noise(ctx)
        for i in range(steps):
            t = torch.full((b,), int(999 * (1 - i / steps)), device=self.device)
            x = self.schedule.eps_to_x0(x, self.eps(x, t, ctx), t)
            if i < steps - 1:
                t_next = torch.full((b,), int(999 * (1 - (i + 1) / steps)), device=self.device)
                step_noise = self._init_noise(ctx) if self.deterministic else torch.randn_like(x)
                x = self.schedule.add_noise(x, step_noise, t_next)
        # A real teacher's eps is calibrated so that x0 comes out roughly unit
        # scale. This one's is random, and `eps_to_x0` divides by
        # alpha(999) ~= 0.0068, so raw output explodes by ~100x and every
        # downstream loss scale becomes meaningless. Standardising keeps the
        # harness numerically representative of a real teacher.
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        std = x.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
        return (x - mean) / std

    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self._dec(latent)
