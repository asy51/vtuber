"""The control state and its temporal smoothing.

Four input sources (mic, chat, hotkeys, webcam) feed one shared state. The
thing that makes them composable is that every driver writes into the *same*
named channel space (`EMOTION_AXES` / `VISEME_AXES` / `POSE_AXES`) with a
weight, and fusion is a weighted average rather than last-writer-wins.

Smoothing time constants differ per group, and that difference is doing real
perceptual work:

* visemes must be nearly instant (~25 ms) or lip-sync reads as dubbed;
* emotion must be slow (~260 ms) or the face twitches on every noisy frame
  from a sentiment classifier;
* pose sits in between, and gets a critically damped spring instead of a plain
  lowpass so head motion has inertia and overshoot like a real neck.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import ControlSpec


@dataclass
class SmoothingParams:
    """Per-group time constants, in seconds."""
    viseme_tau: float = 0.025
    emotion_tau: float = 0.260
    pose_freq: float = 6.0     # spring natural frequency, Hz
    pose_damping: float = 1.0  # 1.0 == critically damped


@dataclass
class ControlState:
    """Current (smoothed) control vector, plus the raw target it chases."""

    spec: ControlSpec = field(default_factory=ControlSpec)
    smoothing: SmoothingParams = field(default_factory=SmoothingParams)

    def __post_init__(self) -> None:
        n = self.spec.dim
        self.target = np.zeros(n, dtype=np.float32)
        self.value = np.zeros(n, dtype=np.float32)
        self.velocity = np.zeros(n, dtype=np.float32)
        # Start at a defined resting expression rather than all-zeros.
        # Note the group offset: `viseme.index("sil")` is an index *within*
        # the viseme tuple, not into the concatenated vector.
        self.target[self.index("emotion", "neutral")] = 1.0
        self.target[self.index("viseme", "sil")] = 1.0
        self.value[:] = self.target

    # -- channel addressing -------------------------------------------------

    def index(self, group: str, name: str) -> int:
        axes = getattr(self.spec, group)
        return self.spec.slice_of(group).start + axes.index(name)

    def set_target(self, group: str, values: np.ndarray) -> None:
        self.target[self.spec.slice_of(group)] = values

    def get(self, group: str) -> np.ndarray:
        return self.value[self.spec.slice_of(group)]

    # -- integration --------------------------------------------------------

    def step(self, dt: float) -> None:
        """Advance smoothing by `dt` seconds."""
        s = self.smoothing
        self._lowpass("viseme", s.viseme_tau, dt)
        self._lowpass("emotion", s.emotion_tau, dt)
        self._spring("pose", s.pose_freq, s.pose_damping, dt)

    def _lowpass(self, group: str, tau: float, dt: float) -> None:
        sl = self.spec.slice_of(group)
        # Exact exponential step, so behaviour is frame-rate independent: a
        # naive `v += (t - v) * dt / tau` changes character when dt varies,
        # which it will the moment a keyframe tick runs long.
        a = 1.0 - np.exp(-dt / max(tau, 1e-6))
        self.value[sl] += (self.target[sl] - self.value[sl]) * a

    def _spring(self, group: str, freq: float, damping: float, dt: float) -> None:
        sl = self.spec.slice_of(group)
        omega = 2.0 * np.pi * freq
        x = self.value[sl] - self.target[sl]
        v = self.velocity[sl]
        # Semi-implicit integration: stable at the step sizes we see even if a
        # frame hitches badly.
        accel = -omega * omega * x - 2.0 * damping * omega * v
        v = v + accel * dt
        self.value[sl] = self.target[sl] + x + v * dt
        self.velocity[sl] = v

    # -- model-facing output ------------------------------------------------

    def vector(self) -> np.ndarray:
        """The (control_dim,) float32 vector the UNet and flow net consume."""
        out = self.value.copy()
        # Emotion and viseme groups are simplex-like; renormalise so the model
        # never sees an out-of-distribution magnitude from driver overlap.
        for group in ("emotion", "viseme"):
            sl = self.spec.slice_of(group)
            v = np.clip(out[sl], 0.0, None)
            total = v.sum()
            out[sl] = v / total if total > 1e-6 else v
        out[self.spec.slice_of("pose")] = np.clip(out[self.spec.slice_of("pose")], -1.0, 1.0)
        return out.astype(np.float32)

    def dominant_emotion(self) -> tuple[str, float]:
        v = self.get("emotion")
        i = int(np.argmax(v))
        return self.spec.emotion[i], float(v[i])
