"""Chat driver: text events -> emotion bids and prompt layers.

This is the driver that most needs the prompt path rather than the control
path. "Someone donated" is not an expression, it is a *scene* change, and the
right response is a temporary prompt layer ("confetti, sparkles", ttl=6s) that
the LDM can actually render -- something no amount of emotion-vector blending
would produce.

Sentiment is a keyword/emoji lexicon by default, which is crude but has two
real virtues: it is instant, and it is inspectable when the avatar reacts
oddly on stream. `classifier` swaps in a real model when you want one.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ...config import ControlSpec
from ..bus import DriverUpdate

#: Minimal emotion lexicon. Weighted so a single strong token does not swamp
#: a long neutral message.
LEXICON: dict[str, list[str]] = {
    "joy": ["lol", "lmao", "haha", "poggers", "pog", "love", "great", "amazing",
            "cute", "yay", "gg", "awesome", "😂", "😁", "🎉", "❤", "😍"],
    "sad": ["sad", "sorry", "rip", "unlucky", "aw", "cry", "😢", "😭", "💔"],
    "anger": ["angry", "mad", "wtf", "trash", "bad", "hate", "scam", "😡", "🤬"],
    "surprise": ["what", "whoa", "wow", "omg", "no way", "really", "😮", "😱"],
    "fear": ["scary", "creepy", "careful", "behind you", "😨", "😰"],
    "disgust": ["gross", "ew", "yuck", "nasty", "🤢"],
    "smug": ["ez", "told you", "called it", "smug", "😏"],
    "shy": ["uwu", "owo", "blush", "senpai", "😳", "🥺"],
    "sleepy": ["sleepy", "tired", "boring", "yawn", "zzz", "😴", "🥱"],
}

#: Stream events that deserve a visible scene change rather than a mood shift.
EVENT_PROMPTS: dict[str, tuple[str, float]] = {
    "subscribe": ("colourful confetti falling, sparkles in the air", 6.0),
    "donation": ("golden sparkles, glowing coins, celebratory", 6.0),
    "raid": ("dramatic lighting, dynamic action pose, speed lines", 8.0),
    "follow": ("small floating hearts, warm glow", 4.0),
}


@dataclass
class ChatDriver:
    spec: ControlSpec = field(default_factory=ControlSpec)
    name: str = "chat"
    enabled: bool = True
    weight: float = 1.2
    window: float = 6.0          # seconds of chat that still counts
    max_messages: int = 64
    classifier: Callable[[str], dict[str, float]] | None = None

    def __post_init__(self) -> None:
        self._msgs: deque[tuple[float, np.ndarray]] = deque(maxlen=self.max_messages)
        self._clock = 0.0
        self._pending_events: list[tuple[str, str, float]] = []
        self._lex = {
            emo: [re.compile(re.escape(w), re.I) for w in words]
            for emo, words in LEXICON.items()
        }

    # -- ingest -------------------------------------------------------------

    def push_message(self, text: str) -> np.ndarray:
        """Add a chat message. Returns the emotion vector it scored."""
        vec = self._score(text)
        self._msgs.append((self._clock, vec))
        return vec

    def push_event(self, kind: str, user: str = "someone") -> None:
        """Signal a stream event (subscribe/donation/raid/follow)."""
        if kind in EVENT_PROMPTS:
            text, ttl = EVENT_PROMPTS[kind]
            self._pending_events.append((f"event_{kind}", text, ttl))
        # Events are inherently high-arousal; bias the mood too.
        boost = {"subscribe": "joy", "donation": "joy", "raid": "surprise",
                 "follow": "joy"}.get(kind)
        if boost:
            v = np.zeros(len(self.spec.emotion), dtype=np.float32)
            v[self.spec.emotion.index(boost)] = 1.0
            self._msgs.append((self._clock, v))

    def _score(self, text: str) -> np.ndarray:
        v = np.zeros(len(self.spec.emotion), dtype=np.float32)
        if self.classifier is not None:
            for emo, s in self.classifier(text).items():
                if emo in self.spec.emotion:
                    v[self.spec.emotion.index(emo)] = float(s)
        else:
            for emo, pats in self._lex.items():
                hits = sum(1 for p in pats if p.search(text))
                if hits:
                    v[self.spec.emotion.index(emo)] += float(hits)
        total = v.sum()
        if total <= 0.0:
            v[self.spec.emotion.index("neutral")] = 1.0
            return v
        return v / total

    # -- driver -------------------------------------------------------------

    def poll(self, dt: float) -> DriverUpdate | None:
        self._clock += dt
        upd = DriverUpdate()

        for name, text, ttl in self._pending_events:
            upd.push_prompt(name, text, 1.0, ttl)
        had_events = bool(self._pending_events)
        self._pending_events.clear()

        cutoff = self._clock - self.window
        while self._msgs and self._msgs[0][0] < cutoff:
            self._msgs.popleft()
        if not self._msgs:
            return upd if had_events else None

        # Recency-weighted mood: chat from 6s ago should barely register.
        acc = np.zeros(len(self.spec.emotion), dtype=np.float32)
        wsum = 0.0
        for t, v in self._msgs:
            w = max(0.0, 1.0 - (self._clock - t) / self.window)
            acc += v * w
            wsum += w
        if wsum <= 0.0:
            return upd if had_events else None
        acc /= wsum

        # Confidence scales with chat volume: one message is weak evidence,
        # a dozen agreeing messages is strong.
        conf = min(1.0, len(self._msgs) / 8.0)
        return upd.bid("emotion", acc, self.weight * conf)
