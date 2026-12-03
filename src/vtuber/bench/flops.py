"""FLOP and parameter accounting, checked against the configured budget.

Uses torch's own FlopCounterMode rather than a hand-rolled analytic model, so
the numbers track whatever the modules actually do.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.flop_counter import FlopCounterMode


@dataclass
class ComponentCost:
    name: str
    gflops: float
    params: int
    budget_gflops: float | None = None

    @property
    def within_budget(self) -> bool | None:
        if self.budget_gflops is None:
            return None
        return self.gflops <= self.budget_gflops

    @property
    def headroom(self) -> float | None:
        if self.budget_gflops is None:
            return None
        return self.budget_gflops - self.gflops


def measure(module: torch.nn.Module, inputs: tuple, name: str,
            budget_gflops: float | None = None) -> ComponentCost:
    module = module.eval()
    counter = FlopCounterMode(display=False)
    with counter, torch.no_grad():
        module(*inputs)
    return ComponentCost(
        name=name,
        gflops=counter.get_total_flops() / 1e9,
        params=sum(p.numel() for p in module.parameters()),
        budget_gflops=budget_gflops,
    )


def profile_all(preset: str = "balanced") -> list[ComponentCost]:
    from ..config import get_config
    from ..models.flow_warp import FlowWarpNet
    from ..models.text_encoder import TinyTextEncoder
    from ..models.tiny_decoder import TinyDecoder
    from ..models.tiny_unet import TinyUNet

    cfg = get_config(preset)
    b = cfg.budget
    unet = TinyUNet(cfg.unet)
    dec = TinyDecoder(cfg.decoder)
    flow = FlowWarpNet(cfg.flow)
    text = TinyTextEncoder(cfg.text)
    return [
        measure(unet, unet.example_inputs(), "unet (keyframe)", b.unet_gflops),
        measure(dec, dec.example_inputs(latent_size=cfg.unet.latent_size),
                "decoder (keyframe)", b.decoder_gflops),
        measure(flow, flow.example_inputs(), "flow (warp tick)", b.flow_gflops),
        measure(text, text.example_inputs(), "text (on prompt change)",
                b.text_encoder_gflops),
    ]
