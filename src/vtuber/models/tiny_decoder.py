"""Tiny latent -> RGB decoder, TAESD-class.

Runs on every keyframe tick, so it gets a 3 GFLOP ceiling. The trick to
staying there is tapering channel width as resolution climbs: a 3x3 conv at
256x256 costs 64x what the same conv costs at 32x32, so the last stage is
almost all resolution and almost no channels.

Trained as a distillation target against the teacher VAE decoder, not jointly
with the UNet, so it can be swapped independently.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import DecoderConfig
from .blocks import group_norm


class PlainResBlock(nn.Module):
    """No modulation: the decoder is conditioning-free by design."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.norm1 = group_norm(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2 = group_norm(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class TinyDecoder(nn.Module):
    def __init__(self, cfg: DecoderConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or DecoderConfig()
        ch = cfg.channels
        self.in_conv = nn.Conv2d(cfg.latent_ch, ch[0], 3, padding=1)
        self.stages = nn.ModuleList()
        depths = cfg.blocks_per_stage
        if isinstance(depths, int):
            depths = (depths,) * len(ch)
        if len(depths) != len(ch):
            raise ValueError("blocks_per_stage must match channels")
        for i, c in enumerate(ch):
            blocks = nn.ModuleList()
            cin = ch[i - 1] if i > 0 else ch[0]
            for b in range(depths[i]):
                blocks.append(PlainResBlock(cin if b == 0 else c, c))
            self.stages.append(blocks)
        self.out_norm = group_norm(ch[-1])
        self.out_conv = nn.Conv2d(ch[-1], cfg.out_ch, 3, padding=1)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        """latent (B,4,s,s) -> RGB (B,3,8s,8s) in [-1, 1]."""
        h = self.in_conv(latent)
        for i, blocks in enumerate(self.stages):
            if i > 0:
                h = F.interpolate(h, scale_factor=2.0, mode="nearest")
            for blk in blocks:
                h = blk(h)
        return torch.tanh(self.out_conv(F.silu(self.out_norm(h))))

    def example_inputs(self, batch: int = 1, latent_size: int = 32, device="cpu",
                       dtype=torch.float32) -> tuple:
        return (torch.randn(batch, self.cfg.latent_ch, latent_size, latent_size,
                            device=device, dtype=dtype),)
