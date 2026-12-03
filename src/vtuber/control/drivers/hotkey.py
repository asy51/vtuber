"""Operator hotkeys and sliders.

Deliberately transport-agnostic: `inject()` pushes an event from anywhere (a
terminal key reader, a websocket from the web UI, a test). That keeps the
driver headless-testable and lets the browser UI drive it over the same path
the keyboard uses.

Hotkey bids carry a high weight so a human override beats the automatic
drivers, and emotion holds decay back to neutral so a forgotten keypress does
not freeze the face permanently.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ...config import ControlSpec
from ..bus import DriverUpdate


@dataclass
class HotkeyDriver:
    spec: ControlSpec = field(default_factory=ControlSpec)
    name: str = "hotkey"
    enabled: bool = True
    weight: float = 4.0
    hold: float = 1.5          # seconds an emotion press stays asserted
    decay: float = 1.0         # seconds to fade back out after the hold

    #: Number keys select emotions in `EMOTION_AXES` order.
    def __post_init__(self) -> None:
        self._emotion = np.zeros(len(self.spec.emotion), dtype=np.float32)
        self._pose = np.zeros(len(self.spec.pose), dtype=np.float32)
        self._age = 1e9
        self._pose_active = False
        self.keymap = {str(i + 1): e for i, e in enumerate(self.spec.emotion[:9])}
        self.keymap["0"] = self.spec.emotion[9] if len(self.spec.emotion) > 9 else "neutral"

    # -- input --------------------------------------------------------------

    def inject(self, key: str) -> bool:
        """Handle a key press. Returns True if it mapped to something."""
        emo = self.keymap.get(key)
        if emo is None:
            return False
        self._emotion[:] = 0.0
        self._emotion[self.spec.emotion.index(emo)] = 1.0
        self._age = 0.0
        return True

    def set_emotion(self, name: str, amount: float = 1.0) -> None:
        self._emotion[:] = 0.0
        self._emotion[self.spec.emotion.index(name)] = float(amount)
        self._age = 0.0

    def set_pose(self, **channels: float) -> None:
        """e.g. `set_pose(yaw=0.3, blink_l=1.0)`."""
        for k, v in channels.items():
            self._pose[self.spec.pose.index(k)] = float(v)
        self._pose_active = True

    def clear(self) -> None:
        self._emotion[:] = 0.0
        self._pose[:] = 0.0
        self._pose_active = False
        self._age = 1e9

    # -- driver -------------------------------------------------------------

    def poll(self, dt: float) -> DriverUpdate | None:
        self._age += dt
        upd = DriverUpdate()
        emitted = False

        if self._age <= self.hold + self.decay:
            # Full weight during the hold, then a linear fade so releasing a
            # key eases out instead of snapping.
            if self._age <= self.hold:
                w = self.weight
            else:
                w = self.weight * max(0.0, 1.0 - (self._age - self.hold) / self.decay)
            if w > 1e-3:
                upd.bid("emotion", self._emotion, w)
                emitted = True

        if self._pose_active:
            upd.bid("pose", self._pose, self.weight)
            emitted = True

        return upd if emitted else None
