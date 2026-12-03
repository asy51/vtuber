"""Webcam driver: face tracking -> pose and eye/brow channels.

Tracking itself is delegated: `push_blendshapes()` accepts an ARKit-style
blendshape dict, which is what MediaPipe Face Landmarker, ARKit and most VTuber
capture apps already emit. That keeps a heavy CV dependency out of the core and
means an existing capture pipeline can drive this without modification.

The webcam owns pose outright. It bids on emotion only weakly, from a few
blendshapes that genuinely map to expression (smile, frown, brow raise),
because a full expression classifier from landmarks is both slow and
unnecessary when the operator has hotkeys.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ...config import ControlSpec
from ..bus import DriverUpdate

#: ARKit blendshape -> pose channel, with a scale factor.
POSE_MAP: dict[str, tuple[str, float]] = {
    "eyeBlinkLeft": ("blink_l", 1.0),
    "eyeBlinkRight": ("blink_r", 1.0),
    "browOuterUpLeft": ("brow_l", 1.0),
    "browOuterUpRight": ("brow_r", 1.0),
}

#: Blendshape -> emotion contribution.
EMOTION_MAP: dict[str, tuple[str, float]] = {
    "mouthSmileLeft": ("joy", 0.5),
    "mouthSmileRight": ("joy", 0.5),
    "mouthFrownLeft": ("sad", 0.5),
    "mouthFrownRight": ("sad", 0.5),
    "browDownLeft": ("anger", 0.5),
    "browDownRight": ("anger", 0.5),
    "browInnerUp": ("surprise", 0.6),
    "jawOpen": ("surprise", 0.4),
    "noseSneerLeft": ("disgust", 0.5),
    "noseSneerRight": ("disgust", 0.5),
}


@dataclass
class WebcamDriver:
    spec: ControlSpec = field(default_factory=ControlSpec)
    name: str = "webcam"
    enabled: bool = True
    pose_weight: float = 3.0
    emotion_weight: float = 1.0
    #: Head rotation in degrees that maps to a full-scale pose channel.
    yaw_range: float = 35.0
    pitch_range: float = 25.0
    roll_range: float = 25.0
    breath_hz: float = 0.25

    def __post_init__(self) -> None:
        self._pose = np.zeros(len(self.spec.pose), dtype=np.float32)
        self._emotion = np.zeros(len(self.spec.emotion), dtype=np.float32)
        self._have = False
        self._t = 0.0

    def push_blendshapes(self, shapes: dict[str, float],
                         head: tuple[float, float, float] | None = None) -> None:
        """`shapes` are ARKit-style 0..1 values; `head` is (yaw,pitch,roll) in degrees."""
        p = np.zeros(len(self.spec.pose), dtype=np.float32)
        if head is not None:
            yaw, pitch, roll = head
            p[self.spec.pose.index("yaw")] = np.clip(yaw / self.yaw_range, -1, 1)
            p[self.spec.pose.index("pitch")] = np.clip(pitch / self.pitch_range, -1, 1)
            p[self.spec.pose.index("roll")] = np.clip(roll / self.roll_range, -1, 1)
            # Lean follows the head, damped: real shoulders lag the skull.
            p[self.spec.pose.index("lean_x")] = np.clip(yaw / self.yaw_range, -1, 1) * 0.4
            p[self.spec.pose.index("lean_y")] = np.clip(pitch / self.pitch_range, -1, 1) * 0.3

        for name, (chan, scale) in POSE_MAP.items():
            if name in shapes:
                p[self.spec.pose.index(chan)] = np.clip(shapes[name] * scale, 0.0, 1.0)

        e = np.zeros(len(self.spec.emotion), dtype=np.float32)
        for name, (emo, scale) in EMOTION_MAP.items():
            if name in shapes:
                e[self.spec.emotion.index(emo)] += float(shapes[name]) * scale
        total = e.sum()
        if total > 1e-6:
            e /= total
        else:
            e[self.spec.emotion.index("neutral")] = 1.0

        self._pose, self._emotion, self._have = p, e, True

    def poll(self, dt: float) -> DriverUpdate | None:
        self._t += dt
        if not self._have:
            return None
        pose = self._pose.copy()
        # Idle breathing is always synthesised, not tracked: it is below the
        # noise floor of landmark capture but very visible if missing.
        pose[self.spec.pose.index("breath")] = float(
            np.sin(2.0 * np.pi * self.breath_hz * self._t)
        )
        return (DriverUpdate()
                .bid("pose", pose, self.pose_weight)
                .bid("emotion", self._emotion, self.emotion_weight))

    def open_capture(self, camera: int = 0):
        """Attach MediaPipe Face Landmarker, if installed, feeding push_blendshapes."""
        import cv2  # optional
        import mediapipe as mp  # optional

        cap = cv2.VideoCapture(camera)
        opts = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path="face_landmarker.task"),
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
        )
        return cap, mp.tasks.vision.FaceLandmarker.create_from_options(opts)
