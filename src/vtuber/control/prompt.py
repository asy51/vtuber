"""Dynamic prompt composition, caching and crossfading.

The naive design -- rebuild a prompt string from the emotion vector every
frame and re-encode it -- fails twice over: it costs a text-encoder pass on
the hot path, and it makes the conditioning jitter at exactly the frequency
the sentiment estimate is noisiest. So responsibility is split:

    continuous, 60 Hz   ->  control vector (FiLM)       : expression, visemes, pose
    discrete, ~0.1 Hz   ->  prompt text (cross-attn)    : identity, outfit, scene, mood

A prompt change therefore means a *semantic* change. It is gated by hysteresis
and minimum dwell time, served from an LRU cache that is pre-warmed in the
background with every emotion variant of the current identity, and crossfaded
by slerp over a few hundred milliseconds so nothing pops.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Protocol

import torch

from .state import ControlState


# --------------------------------------------------------------------------
# Prompt layers
# --------------------------------------------------------------------------

@dataclass
class PromptLayer:
    """One addressable piece of the prompt.

    `ttl` lets a layer expire on its own, which is what makes chat events
    ("someone subscribed") usable as prompt input without leaking state.
    """

    name: str
    text: str
    weight: float = 1.0
    priority: int = 0
    ttl: float | None = None
    born: float = 0.0

    def expired(self, now: float) -> bool:
        """`now` is always supplied by the owning composer's clock.

        Reading `time.monotonic()` here instead would silently break any
        caller using an injected clock, since `born` and `now` would come
        from two unrelated time bases.
        """
        if self.ttl is None:
            return False
        return now - self.born > self.ttl


#: Prompt fragments per emotion axis. Only consulted when the *dominant*
#: emotion changes, never per frame.
EMOTION_PROMPTS: dict[str, str] = {
    "neutral": "calm neutral expression",
    "joy": "bright happy smile, eyes crinkled with delight",
    "sad": "downcast eyes, sorrowful expression",
    "anger": "furrowed brow, angry glare",
    "surprise": "wide eyes, eyebrows raised in surprise",
    "fear": "fearful anxious expression, trembling",
    "disgust": "wrinkled nose, disgusted grimace",
    "smug": "smug confident smirk, half-lidded eyes",
    "shy": "bashful blush, shy averted gaze",
    "sleepy": "drowsy half-closed eyes, sleepy expression",
}


class PromptComposer:
    """Assembles the layer stack into a single prompt string."""

    def __init__(self, identity: str, style: str = "clean anime cel shading, soft rim light",
                 clock: Callable[[], float] = time.monotonic):
        self.clock = clock
        self.layers: dict[str, PromptLayer] = {}
        self.set_layer("identity", identity, priority=100)
        self.set_layer("style", style, priority=-100)

    def set_layer(self, name: str, text: str, weight: float = 1.0,
                  priority: int = 0, ttl: float | None = None) -> None:
        self.layers[name] = PromptLayer(name, text, weight, priority, ttl, self.clock())

    def drop_layer(self, name: str) -> None:
        self.layers.pop(name, None)

    def prune(self, now: float | None = None) -> bool:
        """Remove expired layers. Returns True if anything was removed."""
        now = self.clock() if now is None else now
        dead = [k for k, v in self.layers.items() if v.expired(now)]
        for k in dead:
            del self.layers[k]
        return bool(dead)

    def text(self) -> str:
        now = self.clock()
        live = [l for l in self.layers.values() if not l.expired(now) and l.weight > 0]
        live.sort(key=lambda l: (-l.priority, l.name))
        parts = []
        for l in live:
            # Weighted emphasis in the usual (term:weight) convention; the
            # distilled text encoder is trained to honour it.
            parts.append(l.text if abs(l.weight - 1.0) < 1e-3
                         else f"({l.text}:{l.weight:.2f})")
        return ", ".join(parts)


# --------------------------------------------------------------------------
# Embedding cache + crossfade
# --------------------------------------------------------------------------

class Encoder(Protocol):
    def __call__(self, text: str) -> torch.Tensor:
        """text -> (1, L, ctx_dim)"""


class EmbeddingCache:
    def __init__(self, encoder: Encoder, capacity: int = 64):
        self.encoder = encoder
        self.capacity = capacity
        self._store: OrderedDict[str, torch.Tensor] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, text: str) -> torch.Tensor:
        if text in self._store:
            self.hits += 1
            self._store.move_to_end(text)
            return self._store[text]
        self.misses += 1
        emb = self.encoder(text)
        self._store[text] = emb
        self._store.move_to_end(text)
        while len(self._store) > self.capacity:
            self._store.popitem(last=False)
        return emb

    def contains(self, text: str) -> bool:
        return text in self._store

    def prewarm(self, texts: list[str], budget: int = 2) -> int:
        """Encode up to `budget` not-yet-cached prompts. Call when idle."""
        done = 0
        for t in texts:
            if done >= budget:
                break
            if not self.contains(t):
                self.get(t)
                done += 1
        return done


def slerp(a: torch.Tensor, b: torch.Tensor, t: float, eps: float = 1e-6) -> torch.Tensor:
    """Per-token spherical interpolation between two text embeddings.

    Lerp would shrink the embedding norm mid-transition, which the UNet reads
    as a weaker conditioning signal -- the avatar visibly washes out halfway
    through every prompt change. Slerp holds the norm, falling back to lerp
    where the two are nearly parallel and the formula is ill-conditioned.
    """
    if t <= 0.0:
        return a
    if t >= 1.0:
        return b
    na = a / a.norm(dim=-1, keepdim=True).clamp_min(eps)
    nb = b / b.norm(dim=-1, keepdim=True).clamp_min(eps)
    dot = (na * nb).sum(dim=-1, keepdim=True).clamp(-1.0 + eps, 1.0 - eps)
    omega = torch.acos(dot)
    so = torch.sin(omega)
    parallel = so.abs() < 1e-4
    w_a = torch.sin((1.0 - t) * omega) / so
    w_b = torch.sin(t * omega) / so
    out = w_a * a + w_b * b
    lerped = (1.0 - t) * a + t * b
    return torch.where(parallel, lerped, out)


@dataclass
class ScheduledChange:
    """A prompt edit queued to fire at a given offset in scheduler time."""
    at: float
    layer: str
    text: str
    weight: float = 1.0
    ttl: float | None = None
    fired: bool = False


class PromptScheduler:
    """Owns prompt text over time and hands the runtime a context tensor.

    `update()` is called every frame but does almost nothing on most of them:
    it steps a crossfade and checks a couple of timers. Encoding happens only
    on a genuine text change, and usually hits the pre-warmed cache.
    """

    def __init__(
        self,
        identity: str,
        encoder: Encoder,
        *,
        style: str = "clean anime cel shading, soft rim light",
        crossfade: float = 0.35,
        min_dwell: float = 0.8,
        emotion_enter: float = 0.55,
        emotion_exit: float = 0.40,
        cache_capacity: int = 64,
    ):
        # Time is advanced by the `dt` handed to `update()`, not read from a
        # wall clock. Layer TTLs, the minimum dwell and the crossfade then all
        # run on the same clock as the control smoothing, which makes the
        # scheduler deterministic and keeps it correct wherever frame time and
        # real time diverge -- a headless render, a fast-forward, or simply a
        # frame that ran long.
        self._now = 0.0
        self.composer = PromptComposer(identity, style, clock=lambda: self._now)
        self.cache = EmbeddingCache(encoder, cache_capacity)
        self.crossfade = crossfade
        self.min_dwell = min_dwell
        self.emotion_enter = emotion_enter
        self.emotion_exit = emotion_exit

        self._applied_emotion = "neutral"
        self._last_change = -1e9
        self._schedule: list[ScheduledChange] = []

        self.composer.set_layer("expression", EMOTION_PROMPTS["neutral"], priority=10)
        self._current_text = self.composer.text()
        self._from = self.cache.get(self._current_text)
        self._to = self._from
        self._fade_t = 1.0
        self.changes = 0

    # -- public API ---------------------------------------------------------

    @property
    def text(self) -> str:
        return self._current_text

    @property
    def now(self) -> float:
        """Scheduler time, in seconds of accumulated `dt`."""
        return self._now

    def set_identity(self, text: str) -> None:
        """Swap the character. The expensive case: a guaranteed cache miss."""
        self.composer.set_layer("identity", text, priority=100)
        self._retarget()

    def set_layer(self, name: str, text: str, weight: float = 1.0,
                  priority: int = 0, ttl: float | None = None) -> None:
        self.composer.set_layer(name, text, weight, priority, ttl)
        self._retarget()

    def drop_layer(self, name: str) -> None:
        self.composer.drop_layer(name)
        self._retarget()

    def schedule(self, at: float, layer: str, text: str, weight: float = 1.0,
                 ttl: float | None = None) -> None:
        """Queue a prompt edit for `at` seconds of scheduler time."""
        self._schedule.append(ScheduledChange(at, layer, text, weight, ttl))
        self._schedule.sort(key=lambda s: s.at)

    def emotion_atlas(self) -> list[str]:
        """Every prompt the current identity could switch to via emotion.

        Pre-warming these is what turns an emotion change from a text-encoder
        pass into a dictionary lookup.
        """
        saved = self.composer.layers["expression"]
        out = []
        for name, frag in EMOTION_PROMPTS.items():
            self.composer.set_layer("expression", frag, priority=10)
            out.append(self.composer.text())
        self.composer.layers["expression"] = saved
        return out

    def prewarm(self, budget: int = 2) -> int:
        return self.cache.prewarm(self.emotion_atlas(), budget=budget)

    def update(self, dt: float, state: ControlState) -> torch.Tensor:
        """Step prompt state and return the (1,L,ctx_dim) conditioning."""
        self._now += dt
        now = elapsed = self._now

        fired = False
        for s in self._schedule:
            if not s.fired and elapsed >= s.at:
                self.composer.set_layer(s.layer, s.text, s.weight, ttl=s.ttl)
                s.fired = True
                fired = True

        if self.composer.prune(now) or fired:
            self._retarget()

        self._maybe_switch_emotion(state, now)

        if self._fade_t < 1.0:
            self._fade_t = min(1.0, self._fade_t + dt / max(self.crossfade, 1e-6))
        return self.context()

    def context(self) -> torch.Tensor:
        if self._fade_t >= 1.0:
            return self._to
        return slerp(self._from, self._to, self._smoothstep(self._fade_t))

    @property
    def fading(self) -> bool:
        return self._fade_t < 1.0

    # -- internals ----------------------------------------------------------

    @staticmethod
    def _smoothstep(t: float) -> float:
        return t * t * (3.0 - 2.0 * t)

    def _maybe_switch_emotion(self, state: ControlState, now: float) -> None:
        name, score = state.dominant_emotion()
        if now - self._last_change < self.min_dwell:
            return
        if name == self._applied_emotion:
            return
        # Schmitt trigger: a new emotion must clear `enter` to take over, and
        # the incumbent must have fallen below `exit`. Without the gap, a
        # 50/50 emotion estimate flaps the prompt back and forth.
        incumbent = float(state.get("emotion")[state.spec.emotion.index(self._applied_emotion)])
        if score < self.emotion_enter or incumbent > self.emotion_exit:
            return
        self._applied_emotion = name
        self.composer.set_layer("expression", EMOTION_PROMPTS[name], priority=10)
        self._retarget()

    def _retarget(self) -> None:
        """Re-point the crossfade at whatever the layers now compose to.

        There is no `force` variant on purpose: the composed text is the only
        thing that matters, so if it is unchanged there is genuinely nothing to
        do, however many layers were edited to get there.
        """
        text = self.composer.text()
        if text == self._current_text:
            return
        self._from = self.context()
        self._to = self.cache.get(text)
        self._current_text = text
        self._fade_t = 0.0
        self._last_change = self._now
        self.changes += 1
