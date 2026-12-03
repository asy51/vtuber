"""Driver registry and fusion.

Four very different input sources have to coexist: a mic that updates every
~10 ms, a webcam at 30 Hz, chat messages that arrive in bursts, and a human
mashing hotkeys. Rather than let the last writer win, every driver declares a
*weight* per channel group and the bus takes a weighted average.

That makes the common cases work without special-casing: webcam and hotkeys
can both nudge pose, and a hotkey override wins by declaring a bigger weight;
the mic owns visemes because nothing else bids on them; chat and mic both bid
on emotion and blend in proportion to confidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from ..config import ControlSpec
from .prompt import PromptScheduler
from .state import ControlState


@dataclass
class DriverUpdate:
    """A driver's bid for this poll.

    `groups` maps a channel group to (values, weight). `prompt_layers` lets a
    driver push semantic prompt changes -- the chat driver's main job.
    """

    groups: dict[str, tuple[np.ndarray, float]] = field(default_factory=dict)
    prompt_layers: list[tuple[str, str, float, float | None]] = field(default_factory=list)

    def bid(self, group: str, values: np.ndarray, weight: float = 1.0) -> "DriverUpdate":
        self.groups[group] = (np.asarray(values, dtype=np.float32), float(weight))
        return self

    def push_prompt(self, name: str, text: str, weight: float = 1.0,
                    ttl: float | None = None) -> "DriverUpdate":
        self.prompt_layers.append((name, text, weight, ttl))
        return self


@runtime_checkable
class Driver(Protocol):
    name: str
    enabled: bool

    def poll(self, dt: float) -> DriverUpdate | None:
        """Return this driver's bid, or None if it has nothing new."""


class ControlBus:
    def __init__(self, state: ControlState, prompt: PromptScheduler | None = None,
                 spec: ControlSpec | None = None):
        self.state = state
        self.prompt = prompt
        self.spec = spec or state.spec
        self.drivers: list[Driver] = []
        self.last_weights: dict[str, float] = {}

    def add(self, driver: Driver) -> Driver:
        self.drivers.append(driver)
        return driver

    def remove(self, name: str) -> None:
        self.drivers = [d for d in self.drivers if d.name != name]

    def poll(self, dt: float) -> None:
        """Poll every driver, fuse their bids, and write state targets."""
        accum: dict[str, np.ndarray] = {}
        weights: dict[str, float] = {}

        for d in self.drivers:
            if not getattr(d, "enabled", True):
                continue
            upd = d.poll(dt)
            if upd is None:
                continue
            for group, (values, w) in upd.groups.items():
                if w <= 0.0:
                    continue
                n = len(getattr(self.spec, group))
                if values.shape != (n,):
                    raise ValueError(
                        f"driver {d.name!r} bid {values.shape} for group "
                        f"{group!r}, expected ({n},)"
                    )
                if group not in accum:
                    accum[group] = np.zeros(n, dtype=np.float32)
                    weights[group] = 0.0
                accum[group] += values * w
                weights[group] += w
            if self.prompt is not None:
                for name, text, w, ttl in upd.prompt_layers:
                    self.prompt.set_layer(name, text, weight=w, ttl=ttl)

        for group, total in accum.items():
            w = weights[group]
            if w > 0.0:
                self.state.set_target(group, total / w)
        self.last_weights = weights
