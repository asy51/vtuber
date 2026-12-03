"""Wiring: assemble a complete, driveable avatar from a preset.

The pieces compose in several valid ways (which is why they are separate), but
there is one arrangement everything else is calibrated against, and this is it.
Use `build_avatar` unless you specifically need a different wiring.

It also closes the loop the components leave open: `PromptScheduler` wants a
`text -> (1,L,ctx_dim)` callable, while `TinyTextEncoder` wants token ids. The
`TextEncoderAdapter` in between owns tokenisation and caching so neither has to.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import torch

from ..config import AvatarConfig, get_config
from ..control.bus import ControlBus
from ..control.drivers.chat import ChatDriver
from ..control.drivers.hotkey import HotkeyDriver
from ..control.drivers.mic import MicDriver
from ..control.drivers.webcam import WebcamDriver
from ..control.prompt import PromptScheduler
from ..models.flow_warp import FlowWarpNet
from ..models.text_encoder import TinyTextEncoder
from ..models.tiny_decoder import TinyDecoder
from ..models.tiny_unet import TinyUNet
from .engine import AvatarEngine


class TextEncoderAdapter:
    """Turns `TinyTextEncoder` into the `text -> embedding` callable the
    prompt scheduler expects.

    Tokenisation is pluggable because the right answer differs by deployment:
    a real CLIP tokenizer when `transformers` is present, and otherwise a
    word-level hash over the pruned vocabulary -- the same scheme the browser
    client uses, so Python and JS agree on what a prompt means.
    """

    def __init__(self, encoder: TinyTextEncoder, *, device="cuda",
                 dtype: torch.dtype = torch.float16, tokenizer=None):
        self.encoder = encoder.to(device, dtype).eval().requires_grad_(False)
        self.device, self.dtype = torch.device(device), dtype
        self.tokenizer = tokenizer
        self.max_len = encoder.cfg.max_len
        self.vocab_size = encoder.cfg.vocab_size

    def tokenize(self, text: str) -> torch.Tensor:
        if self.tokenizer is not None:
            out = self.tokenizer(text, padding="max_length", max_length=self.max_len,
                                 truncation=True, return_tensors="pt")
            return out.input_ids.to(self.device)
        words = [w for w in text.lower().replace(",", " ").split() if w]
        ids = [abs(hash("".join(c for c in w if c.isalnum()))) % self.vocab_size
               for w in words][: self.max_len]
        ids += [0] * (self.max_len - len(ids))
        return torch.tensor([ids], device=self.device)

    @torch.inference_mode()
    def __call__(self, text: str) -> torch.Tensor:
        return self.encoder(self.tokenize(text))


@dataclass
class Avatar:
    """Everything a caller needs to run and drive the avatar."""

    engine: AvatarEngine
    bus: ControlBus
    prompt: PromptScheduler
    hotkeys: HotkeyDriver
    mic: MicDriver
    chat: ChatDriver
    webcam: WebcamDriver
    cfg: AvatarConfig

    def tick(self, dt: float | None = None):
        """One output frame. Polls drivers, then runs the engine."""
        period = self.cfg.budget.frame_period_ms / 1000.0
        dt = period if dt is None else dt
        self.bus.poll(dt)
        return self.engine.tick(dt)

    def run(self, n_frames: int, dt: float | None = None):
        for _ in range(n_frames):
            self.tick(dt)
        return self.engine.stats

    def prewarm(self, budget: int = 4) -> int:
        """Encode the emotion atlas so mood changes never hit the encoder."""
        total = 0
        while True:
            n = self.prompt.prewarm(budget=budget)
            total += n
            if n == 0:
                return total


def build_avatar(
    preset: str | AvatarConfig = "balanced",
    *,
    identity: str = "silver-haired anime girl with blue eyes, twin tails",
    style: str = "clean anime cel shading, soft rim light",
    checkpoints: str | Path | None = None,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
    cuda_graphs: bool = True,
    tokenizer=None,
    prewarm: bool = True,
) -> Avatar:
    """Build the full stack. `checkpoints` loads a `vtuber-distill` output dir."""
    cfg = preset if isinstance(preset, AvatarConfig) else get_config(preset)

    unet, dec = TinyUNet(cfg.unet), TinyDecoder(cfg.decoder)
    flow, text = FlowWarpNet(cfg.flow), TinyTextEncoder(cfg.text)

    if checkpoints is not None:
        ckpt = Path(checkpoints)
        for module, name in ((unet, "unet"), (dec, "decoder"),
                             (flow, "flow"), (text, "text")):
            f = ckpt / f"{name}.pt"
            if f.exists():
                module.load_state_dict(torch.load(f, map_location="cpu"))

    encoder = TextEncoderAdapter(text, device=device, dtype=dtype, tokenizer=tokenizer)
    prompt = PromptScheduler(identity, encoder, style=style)

    engine = AvatarEngine(cfg, unet=unet, decoder=dec, flow=flow, prompt=prompt,
                          device=device, dtype=dtype, cuda_graphs=cuda_graphs)

    bus = ControlBus(engine.state, prompt=prompt, spec=cfg.control)
    hotkeys = bus.add(HotkeyDriver(spec=cfg.control))
    mic = bus.add(MicDriver(spec=cfg.control))
    chat = bus.add(ChatDriver(spec=cfg.control))
    webcam = bus.add(WebcamDriver(spec=cfg.control))

    avatar = Avatar(engine, bus, prompt, hotkeys, mic, chat, webcam, cfg)
    if prewarm:
        avatar.prewarm()
    return avatar
