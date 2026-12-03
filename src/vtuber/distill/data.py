"""Training data sources.

The interesting one is `ControlPromptSampler`, which implements the trick the
whole control scheme rests on: **move expression from the text prompt into the
FiLM vector.**

The teacher only knows how to be told things in words, so it is asked for
"silver-haired anime girl, bright happy smile". The student is given the
identity half only -- "silver-haired anime girl" -- plus a control vector with
`joy` set. Training against that pair forces the expression information
through the cheap 60 Hz FiLM path instead of the expensive text path, which is
exactly the split the runtime needs.

Each sample also carries a *pair* of expressions, so the student simultaneously
learns the temporal `prev_latent` conditioning: given where the face was and
where the expression is going, predict the next keyframe.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import torch

from ..config import ControlSpec
from ..control.prompt import EMOTION_PROMPTS

#: Identity prompts. Swap for your own character bank, or a real caption set.
IDENTITY_BANK: list[str] = [
    "silver-haired anime girl with blue eyes, twin tails",
    "anime boy with messy black hair, green eyes, hoodie",
    "pink-haired anime girl, cat ears, choker",
    "anime woman with long blonde braid, red eyes",
    "anime catgirl, white hair, oversized sweater",
    "anime boy with glasses, brown hair, school uniform",
    "anime girl with short teal bob, freckles",
    "anime vampire girl, dark hair, gothic dress",
]

STYLE_BANK: list[str] = [
    "clean anime cel shading, soft rim light",
    "soft pastel anime illustration, flat colours",
    "crisp lineart anime portrait, studio lighting",
]


@dataclass
class ControlSample:
    identity: str
    teacher_prompt_prev: str
    teacher_prompt_next: str
    student_prompt: str
    control_prev: np.ndarray
    control_next: np.ndarray
    emotion_prev: str
    emotion_next: str


@dataclass
class ControlPromptSampler:
    spec: ControlSpec = field(default_factory=ControlSpec)
    identities: list[str] = field(default_factory=lambda: list(IDENTITY_BANK))
    styles: list[str] = field(default_factory=lambda: list(STYLE_BANK))
    seed: int = 0
    #: Probability the two halves of a pair share an expression. Some fraction
    #: must be static, or the model never learns to hold a steady face.
    p_same: float = 0.25
    #: Probability of a blended (two-emotion) control vector rather than a
    #: one-hot. Without these the FiLM path only ever sees basis vectors and
    #: interpolates badly at run time.
    p_blend: float = 0.35

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)

    def _control(self, emotion: str, blend_with: str | None = None,
                 alpha: float = 1.0) -> np.ndarray:
        v = np.zeros(self.spec.dim, dtype=np.float32)
        e0 = self.spec.slice_of("emotion").start
        v[e0 + self.spec.emotion.index(emotion)] = alpha
        if blend_with is not None:
            v[e0 + self.spec.emotion.index(blend_with)] = 1.0 - alpha
        # Resting viseme and a little pose jitter, so these channels are not
        # constant-zero during training and therefore dead at inference.
        v[self.spec.slice_of("viseme").start] = 1.0
        p = self.spec.slice_of("pose")
        v[p] = np.asarray(
            [self.rng.uniform(-0.3, 0.3) for _ in range(len(self.spec.pose))],
            dtype=np.float32,
        )
        return v

    def _prompt_for(self, emotion: str, blend_with: str | None, alpha: float) -> str:
        frag = EMOTION_PROMPTS[emotion]
        if blend_with is not None and alpha < 0.85:
            # Mirror the blend in words so the teacher renders the mixture the
            # control vector describes.
            frag = f"({EMOTION_PROMPTS[emotion]}:{alpha:.2f}), ({EMOTION_PROMPTS[blend_with]}:{1-alpha:.2f})"
        return frag

    def sample(self) -> ControlSample:
        identity = self.rng.choice(self.identities)
        style = self.rng.choice(self.styles)
        emos = list(self.spec.emotion)

        e_prev = self.rng.choice(emos)
        e_next = e_prev if self.rng.random() < self.p_same else self.rng.choice(emos)

        def make(e: str) -> tuple[np.ndarray, str]:
            if self.rng.random() < self.p_blend:
                other = self.rng.choice([x for x in emos if x != e])
                alpha = self.rng.uniform(0.5, 0.95)
                return self._control(e, other, alpha), self._prompt_for(e, other, alpha)
            return self._control(e), self._prompt_for(e, None, 1.0)

        c_prev, frag_prev = make(e_prev)
        c_next, frag_next = make(e_next)

        return ControlSample(
            identity=identity,
            teacher_prompt_prev=f"{identity}, {frag_prev}, {style}",
            teacher_prompt_next=f"{identity}, {frag_next}, {style}",
            # The student is told identity and style only. Expression is the
            # control vector's job.
            student_prompt=f"{identity}, {style}",
            control_prev=c_prev,
            control_next=c_next,
            emotion_prev=e_prev,
            emotion_next=e_next,
        )

    def batch(self, n: int) -> list[ControlSample]:
        return [self.sample() for _ in range(n)]


def controls_to_tensor(samples: list[ControlSample], which: str,
                       device="cuda", dtype=torch.float32) -> torch.Tensor:
    arr = np.stack([getattr(s, f"control_{which}") for s in samples])
    return torch.from_numpy(arr).to(device, dtype)
