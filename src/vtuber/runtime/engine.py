"""The real-time engine: two kinds of tick, one frame clock.

Every output frame is one `tick()`. A tick is either

  * a **keyframe**: sample noise, one UNet pass, one decode. Expensive.
  * a **warp tick**: one flow-net pass at latent resolution, then resample the
    last decoded RGB frame. ~20x cheaper.

Keyframes are scheduled by elapsed time, not by frame count, so a hitch does
not shift the whole cadence. Two details carry most of the visual quality:

`noise_persistence` -- consecutive keyframes share most of their noise, rotated
slightly on the unit sphere. Independent noise per keyframe makes the avatar
boil at the keyframe rate, because the model is free to resolve ambiguous
detail differently each time.

the quality governor -- if keyframes consistently overrun the frame period the
engine lowers the keyframe rate rather than dropping frames. Degrading motion
smoothness is far less noticeable than stuttering the output.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from ..config import AvatarConfig, get_config
from ..control.prompt import PromptScheduler
from ..control.state import ControlState
from ..models.flow_warp import FlowWarpNet
from ..models.tiny_decoder import TinyDecoder
from ..models.tiny_unet import TinyUNet
from .pipeline import KeyframePipeline, WarpPipeline


@dataclass
class TickStats:
    kind: str                 # "keyframe" | "warp"
    gpu_ms: float
    frame_index: int
    prompt_changed: bool = False


@dataclass
class EngineStats:
    frames: int = 0
    keyframes: int = 0
    warps: int = 0
    overruns: int = 0
    keyframe_ms: list[float] = field(default_factory=list)
    warp_ms: list[float] = field(default_factory=list)
    governor_events: int = 0
    prewarm_encodes: int = 0

    def summary(self, period_ms: float) -> dict:
        def pct(xs, q):
            return float(np.percentile(xs, q)) if xs else 0.0
        return {
            "frames": self.frames,
            "keyframes": self.keyframes,
            "warps": self.warps,
            "overruns": self.overruns,
            "overrun_pct": 100.0 * self.overruns / max(self.frames, 1),
            "keyframe_ms_p50": pct(self.keyframe_ms, 50),
            "keyframe_ms_p99": pct(self.keyframe_ms, 99),
            "warp_ms_p50": pct(self.warp_ms, 50),
            "warp_ms_p99": pct(self.warp_ms, 99),
            "frame_period_ms": period_ms,
            "governor_events": self.governor_events,
            "prewarm_encodes": self.prewarm_encodes,
        }


class AvatarEngine:
    def __init__(
        self,
        cfg: AvatarConfig | None = None,
        *,
        unet: TinyUNet | None = None,
        decoder: TinyDecoder | None = None,
        flow: FlowWarpNet | None = None,
        prompt: PromptScheduler | None = None,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float16,
        noise_persistence: float = 0.85,
        governor: bool = True,
        seed: int = 0,
        cuda_graphs: bool = True,
        idle_prewarm: bool = True,
    ):
        self.cfg = cfg = cfg or get_config()
        self.device = torch.device(device)
        self.dtype = dtype
        self.noise_persistence = noise_persistence
        self.governor = governor
        self.idle_prewarm = idle_prewarm

        self.unet = (unet or TinyUNet(cfg.unet)).to(self.device, dtype).eval()
        self.decoder = (decoder or TinyDecoder(cfg.decoder)).to(self.device, dtype).eval()
        self.flow = (flow or FlowWarpNet(cfg.flow)).to(self.device, dtype).eval()
        self.prompt = prompt
        self.state = ControlState(spec=cfg.control)

        self._cuda = self.device.type == "cuda"
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        s = cfg.unet.latent_size
        self._noise = torch.randn(1, cfg.unet.latent_ch, s, s, generator=self.gen,
                                  device=self.device, dtype=self.dtype)
        self._prev_latent = torch.zeros_like(self._noise)
        self._prev_rgb: torch.Tensor | None = None
        self._ctx = torch.zeros(1, cfg.text.max_len, cfg.unet.ctx_dim,
                                device=self.device, dtype=self.dtype)
        self._control_at_keyframe = self.state.vector()

        # One composite module per tick kind, so each becomes one CUDA graph
        # (and later one ONNX graph).
        self.keyframe_pipe = KeyframePipeline(self.unet, self.decoder)
        self.warp_pipe = WarpPipeline(self.flow)
        self._kf_graph = None
        self._warp_graph = None
        if cuda_graphs and self._is_cuda(device):
            self._capture_graphs()

        self.keyframe_hz = float(cfg.budget.keyframe_hz)
        self._next_keyframe_at = 0.0
        self._elapsed = 0.0
        self.frame_index = 0
        self.stats = EngineStats()

    @staticmethod
    def _is_cuda(device) -> bool:
        return torch.device(device).type == "cuda" and torch.cuda.is_available()

    def _capture_graphs(self) -> None:
        """Capture both tick kinds. Falls back to eager if capture fails.

        Capture is genuinely fragile (it forbids CPU syncs, dynamic shapes and
        some allocator patterns), so a failure degrades to eager execution with
        a warning rather than taking the process down.
        """
        from ..bench.latency import CudaGraphRunner
        s = self.cfg.unet.latent_size
        img = self.cfg.image_size
        d, dt = self.device, self.dtype
        kf_in = (
            torch.randn(1, self.cfg.unet.latent_ch, s, s, device=d, dtype=dt),
            torch.zeros(1, self.cfg.unet.latent_ch, s, s, device=d, dtype=dt),
            torch.full((1,), 999.0, device=d, dtype=dt),
            torch.zeros(1, self.cfg.control.dim, device=d, dtype=dt),
            torch.zeros(1, self.cfg.text.max_len, self.cfg.unet.ctx_dim, device=d, dtype=dt),
        )
        warp_in = (
            torch.zeros(1, self.cfg.unet.latent_ch, s, s, device=d, dtype=dt),
            torch.zeros(1, 3, img, img, device=d, dtype=dt),
            torch.zeros(1, self.cfg.control.dim, device=d, dtype=dt),
            torch.zeros(1, self.cfg.control.dim, device=d, dtype=dt),
            torch.zeros(1, device=d, dtype=dt),
        )
        try:
            self._kf_graph = CudaGraphRunner(self.keyframe_pipe, kf_in)
            self._warp_graph = CudaGraphRunner(self.warp_pipe, warp_in)
        except Exception as exc:
            import warnings
            warnings.warn(f"CUDA graph capture failed ({type(exc).__name__}: {exc}); "
                          "falling back to eager. Expect ~4x higher latency.")
            self._kf_graph = self._warp_graph = None

    @property
    def graphed(self) -> bool:
        return self._kf_graph is not None

    # -- conditioning -------------------------------------------------------

    def _control_tensor(self, vec: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(vec).to(self.device, self.dtype).unsqueeze(0)

    def _refresh_context(self, dt: float) -> bool:
        """Pull conditioning from the prompt scheduler, if one is attached."""
        if self.prompt is None:
            return False
        before = self.prompt.changes
        ctx = self.prompt.update(dt, self.state)
        self._ctx = ctx.to(self.device, self.dtype)
        return self.prompt.changes != before

    # -- the two tick kinds -------------------------------------------------

    def _rotate_noise(self) -> torch.Tensor:
        """Slerp-ish noise rotation: keeps unit variance, decorrelates slowly."""
        a = self.noise_persistence
        fresh = torch.randn(self._noise.shape, generator=self.gen,
                            device=self.device, dtype=self.dtype)
        self._noise = a * self._noise + (1.0 - a * a) ** 0.5 * fresh
        return self._noise

    @torch.inference_mode()
    def _keyframe(self, control: torch.Tensor) -> torch.Tensor:
        noise = self._rotate_noise()
        t = torch.full((1,), 999.0, device=self.device, dtype=self.dtype)
        if self._kf_graph is not None:
            latent, rgb = self._kf_graph.run(noise, self._prev_latent, t, control, self._ctx)
        else:
            latent, rgb = self.keyframe_pipe(noise, self._prev_latent, t, control, self._ctx)
        # Copy out of the graph's static output buffers: they are overwritten
        # by the next replay, while warp ticks keep reading both of these.
        self._prev_latent = latent.clone()
        self._prev_rgb = rgb.clone()
        return self._prev_rgb

    @torch.inference_mode()
    def _warp(self, control_prev: torch.Tensor, control_now: torch.Tensor,
              phase: float) -> torch.Tensor:
        ph = torch.full((1,), phase, device=self.device, dtype=self.dtype)
        args = (self._prev_latent, self._prev_rgb, control_prev, control_now, ph)
        if self._warp_graph is not None:
            return self._warp_graph.run(*args)
        return self.warp_pipe(*args)

    # -- main loop ----------------------------------------------------------

    def tick(self, dt: float | None = None) -> tuple[torch.Tensor, TickStats]:
        """Produce exactly one output frame."""
        period = self.cfg.budget.frame_period_ms / 1000.0
        dt = period if dt is None else dt
        self._elapsed += dt
        self.state.step(dt)
        changed = self._refresh_context(dt)

        control_now = self._control_tensor(self.state.vector())
        # First frame must be a keyframe: there is nothing to warp from.
        want_keyframe = self._prev_rgb is None or self._elapsed >= self._next_keyframe_at

        if self._cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        if want_keyframe:
            frame = self._keyframe(control_now)
            self._control_at_keyframe = self.state.vector()
            self._next_keyframe_at = self._elapsed + 1.0 / self.keyframe_hz
            kind = "keyframe"
        else:
            phase = 1.0 - (self._next_keyframe_at - self._elapsed) * self.keyframe_hz
            frame = self._warp(
                self._control_tensor(self._control_at_keyframe), control_now,
                float(np.clip(phase, 0.0, 1.0)),
            )
            kind = "warp"

        if self._cuda:
            torch.cuda.synchronize()
        gpu_ms = (time.perf_counter() - t0) * 1000.0

        # Spend warp-tick headroom re-warming the prompt atlas. This matters
        # more than it first appears: the atlas is only valid while the
        # non-expression layers hold still, so the moment a chat event adds a
        # layer, every emotion variant becomes a novel combination and an
        # emotion change costs a text-encoder pass on a keyframe again. A warp
        # tick uses ~0.5 ms of a 16.7 ms budget, and one encode is ~1.7 ms, so
        # this is close to free -- and only ever runs on the cheap tick.
        if kind == "warp" and self.idle_prewarm and self.prompt is not None:
            self.stats.prewarm_encodes += self.prompt.prewarm(budget=1)

        self.frame_index += 1
        self.stats.frames += 1
        if kind == "keyframe":
            self.stats.keyframes += 1
            self.stats.keyframe_ms.append(gpu_ms)
        else:
            self.stats.warps += 1
            self.stats.warp_ms.append(gpu_ms)
        if gpu_ms > self.cfg.budget.frame_period_ms:
            self.stats.overruns += 1
            self._maybe_govern()

        return frame, TickStats(kind, gpu_ms, self.frame_index, changed)

    def _maybe_govern(self) -> None:
        """Back off the keyframe rate when we cannot hold the frame period.

        Only triggers on sustained overrun (one in four of the last keyframes),
        so a single scheduling hiccup does not permanently degrade motion.
        """
        if not self.governor:
            return
        recent = self.stats.keyframe_ms[-8:]
        if len(recent) < 8:
            return
        period = self.cfg.budget.frame_period_ms
        if sum(1 for m in recent if m > period) >= 2 and self.keyframe_hz > 4.0:
            self.keyframe_hz = max(4.0, self.keyframe_hz * 0.8)
            self.stats.governor_events += 1
            self.stats.keyframe_ms = self.stats.keyframe_ms[-4:]

    def run(self, n_frames: int, dt: float | None = None) -> EngineStats:
        for _ in range(n_frames):
            self.tick(dt)
        return self.stats

    @staticmethod
    def to_uint8(frame: torch.Tensor) -> np.ndarray:
        """(1,3,H,W) in [-1,1] -> (H,W,3) uint8."""
        x = (frame[0].float().clamp(-1, 1) + 1.0) * 127.5
        return x.permute(1, 2, 0).round().to(torch.uint8).cpu().numpy()
