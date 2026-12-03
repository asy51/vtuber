"""Composite modules: one per tick kind.

Grouping the whole tick into a single module serves two purposes at once.

At runtime it lets us capture one CUDA graph per tick kind, so a keyframe is a
single submission instead of ~130 kernel launches -- which, as `bench.latency`
shows, is where most of the wall-clock actually goes at this model size.

At export time these are precisely the two ONNX graphs the WebGPU client needs,
so the thing we benchmark and the thing we ship are the same object.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..models.flow_warp import FlowWarpNet, apply_warp
from ..models.tiny_decoder import TinyDecoder
from ..models.tiny_unet import TinyUNet


class KeyframePipeline(nn.Module):
    """noise + conditioning -> (latent, rgb). The expensive tick."""

    def __init__(self, unet: TinyUNet, decoder: TinyDecoder):
        super().__init__()
        self.unet = unet
        self.decoder = decoder

    def forward(
        self,
        noise: torch.Tensor,
        prev_latent: torch.Tensor,
        t: torch.Tensor,
        control: torch.Tensor,
        ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.unet(noise, prev_latent, t, control, ctx)
        return latent, self.decoder(latent)

    def example_inputs(self, batch: int = 1, device="cpu", dtype=torch.float32) -> tuple:
        return self.unet.example_inputs(batch, device, dtype)


class WarpPipeline(nn.Module):
    """last frame + control delta -> next rgb. The cheap tick."""

    def __init__(self, flow: FlowWarpNet):
        super().__init__()
        self.flow = flow

    def forward(
        self,
        prev_latent: torch.Tensor,
        prev_rgb: torch.Tensor,
        control_prev: torch.Tensor,
        control_now: torch.Tensor,
        phase: torch.Tensor,
    ) -> torch.Tensor:
        flow, mask, residual = self.flow(prev_latent, control_prev, control_now, phase)
        return apply_warp(prev_rgb, flow, mask, residual)

    def example_inputs(self, batch: int = 1, image_size: int = 256,
                       device="cpu", dtype=torch.float32) -> tuple:
        pl, cp, cn, ph = self.flow.example_inputs(batch, device, dtype)
        rgb = torch.zeros(batch, 3, image_size, image_size, device=device, dtype=dtype)
        return (pl, rgb, cp, cn, ph)
