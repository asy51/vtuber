"""Real-time avatar renderer on a pretrained one-step LDM (SD-Turbo + TAESD).

No training: identity, expression and mouth all go through the text
cross-attention of an off-the-shelf model.

How it stays a *stable* avatar rather than a slideshow of strangers:

  - **Fixed initial noise.** SD-Turbo is a one-step model, so the image is a
    deterministic function of (noise, text embedding). Holding the noise fixed
    holds composition and identity; only the conditioning moves.
  - **Embedding atlas instead of per-frame encoding.** When the character
    prompt changes we encode every (emotion x mouth) variant once. A frame's
    conditioning is then a weighted blend of cached embeddings driven by the
    30-float control vector -- no text encoder on the hot path, and expression
    changes are continuous instead of popping between prompts.
  - **Norm-preserving blend.** A plain weighted sum shrinks per-token norms
    mid-blend (the UNet reads that as weaker conditioning and the image washes
    out), so each token is rescaled to the weighted mean of its source norms.

What this cannot do: head pose, blinks and per-viseme mouth shapes. Text
conditioning only resolves "open mouth" vs "closed mouth"; those need a
model trained on control signals (the `distill` path) or a ControlNet.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from ..control.prompt import EMOTION_PROMPTS

EMOTION_AXES = ["neutral", "joy", "sad", "anger", "surprise",
                "fear", "disgust", "smug", "shy", "sleepy"]
VISEME_AXES = ["sil", "AI", "E", "O", "U", "MBP", "FV", "L", "WQ", "etc"]
MOUTH = {"closed": "closed mouth", "open": "mouth wide open, talking, teeth visible"}

DEFAULT_STYLE = "anime style portrait, upper body, looking at viewer, clean cel shading, simple background"


@dataclass
class RenderStats:
    frame_ms: list[float] = field(default_factory=list)
    atlas_ms: float = 0.0
    atlas_builds: int = 0

    def push(self, ms: float) -> None:
        self.frame_ms.append(ms)
        if len(self.frame_ms) > 120:
            self.frame_ms.pop(0)

    def p50(self) -> float:
        return float(np.median(self.frame_ms)) if self.frame_ms else float("nan")


class LiveRenderer:
    def __init__(self, model_id: str = "stabilityai/sd-turbo",
                 decoder_id: str = "madebyollin/taesd",
                 size: int = 512, device: str = "cuda",
                 cuda_graph: bool = True, seed: int = 0):
        from diffusers import AutoencoderTiny, UNet2DConditionModel
        from diffusers import EulerDiscreteScheduler
        from transformers import CLIPTextModel, CLIPTokenizer

        if size % 64:
            raise ValueError("size must be a multiple of 64")
        self.device = torch.device(device)
        self.dtype = torch.float16
        self.size = size
        kw = dict(torch_dtype=self.dtype, variant="fp16")
        self.tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
        self.text = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", **kw)
        self.unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", **kw)
        self.vae = AutoencoderTiny.from_pretrained(decoder_id, torch_dtype=self.dtype)
        for m in (self.text, self.unet, self.vae):
            m.to(self.device).eval().requires_grad_(False)

        sched = EulerDiscreteScheduler.from_pretrained(model_id, subfolder="scheduler")
        a = sched.alphas_cumprod[999].item()
        self._sqrt_a, self._sqrt_1ma = a ** 0.5, (1 - a) ** 0.5

        n = size // 8
        # Static buffers: the CUDA graph reads and writes these addresses only.
        self._noise = torch.empty(1, 4, n, n, device=self.device, dtype=self.dtype)
        self._ctx = torch.zeros(1, 77, self.text.config.hidden_size,
                                device=self.device, dtype=self.dtype)
        self._t = torch.tensor([999], device=self.device)
        self._out: torch.Tensor | None = None
        self._graph: torch.cuda.CUDAGraph | None = None
        self.reseed(seed)

        self.atlas: torch.Tensor | None = None   # (E, 2, 77, D): emotion x {closed, open}
        self.atlas_norms: torch.Tensor | None = None
        self.prompt = ""
        self.stats = RenderStats()
        if cuda_graph and self.device.type == "cuda":
            self._capture()

    # -- conditioning ------------------------------------------------------

    @torch.no_grad()
    def _encode(self, prompts: list[str]) -> torch.Tensor:
        ids = self.tokenizer(prompts, padding="max_length", max_length=77,
                             truncation=True, return_tensors="pt").input_ids
        return self.text(ids.to(self.device))[0]

    @torch.no_grad()
    def set_prompt(self, identity: str, style: str = DEFAULT_STYLE) -> None:
        """Encode every emotion x mouth variant of this character, once."""
        identity = identity.strip() or "an anime girl"
        if identity == self.prompt and self.atlas is not None:
            return
        t0 = time.perf_counter()
        prompts = [f"{identity}, {EMOTION_PROMPTS[e]}, {MOUTH[m]}, {style}"
                   for e in EMOTION_AXES for m in ("closed", "open")]
        emb = self._encode(prompts).view(len(EMOTION_AXES), 2, 77, -1)
        self.atlas = emb
        self.atlas_norms = emb.float().norm(dim=-1, keepdim=True)
        self.prompt = identity
        torch.cuda.synchronize(self.device) if self.device.type == "cuda" else None
        self.stats.atlas_ms = (time.perf_counter() - t0) * 1000
        self.stats.atlas_builds += 1

    @torch.no_grad()
    def blend(self, control: np.ndarray) -> torch.Tensor:
        """30-float control vector -> (1, 77, D) conditioning."""
        ne, nv = len(EMOTION_AXES), len(VISEME_AXES)
        emo = np.clip(np.asarray(control[:ne], dtype=np.float32), 0, None)
        emo = emo / emo.sum() if emo.sum() > 1e-6 else np.eye(ne, dtype=np.float32)[0]
        vis = np.clip(np.asarray(control[ne:ne + nv], dtype=np.float32), 0, None)
        closed = vis[VISEME_AXES.index("sil")] + vis[VISEME_AXES.index("MBP")]
        openness = float(np.clip(1.0 - closed / max(vis.sum(), 1e-6), 0, 1)) if vis.sum() > 1e-6 else 0.0

        w = torch.tensor(np.outer(emo, [1 - openness, openness]),
                         device=self.device, dtype=torch.float32)[..., None, None]
        a = self.atlas.float()
        mixed = (w * a).sum(dim=(0, 1))
        target_norm = (w * self.atlas_norms).sum(dim=(0, 1))
        mixed = mixed * (target_norm / mixed.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        return mixed[None].to(self.dtype)

    # -- the frame ---------------------------------------------------------

    def reseed(self, seed: int) -> None:
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        self.seed = int(seed)
        self._noise.copy_(torch.randn(self._noise.shape, generator=g).to(self._noise))

    def _forward(self) -> torch.Tensor:
        eps = self.unet(self._noise, self._t, encoder_hidden_states=self._ctx).sample
        x0 = (self._noise - self._sqrt_1ma * eps) / self._sqrt_a
        img = self.vae.decode(x0).sample              # [-1, 1]
        return ((img[0].clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0)

    @torch.no_grad()
    def _capture(self) -> None:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._forward()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._out = self._forward()
        self._graph = g

    @torch.no_grad()
    def render(self, control: np.ndarray) -> np.ndarray:
        """-> (H, W, 3) uint8."""
        if self.atlas is None:
            self.set_prompt("")
        t0 = time.perf_counter()
        self._ctx.copy_(self.blend(control))
        if self._graph is not None:
            self._graph.replay()
            out = self._out
        else:
            out = self._forward()
        frame = out.cpu().numpy()
        self.stats.push((time.perf_counter() - t0) * 1000)
        return frame
