"""The student UNet: one denoising step, ~16M params, ~5 GFLOPs.

Three things make it small enough to matter:

1. **Single step.** It is distilled to map noise directly to a clean latent, so
   there is no sampler loop and no CFG (guidance is distilled in, which also
   halves the batch the teacher needed).
2. **Control by modulation, not attention.** Emotion/viseme/pose arrive as a
   FiLM vector. Cross-attention only carries the text embedding, and only at
   the two coarsest levels where tokens are cheap.
3. **Temporal conditioning.** The previous keyframe latent is concatenated to
   the input. Without it, consecutive keyframes are independent samples and the
   avatar boils; with it the model learns to move rather than to re-draw.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import UNetConfig
from .blocks import Attention, Downsample, ModulationMLP, ResBlock, Upsample, group_norm


class TinyUNet(nn.Module):
    def __init__(self, cfg: UNetConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or UNetConfig()
        ch = cfg.channels
        self.mod = ModulationMLP(cfg.control_dim, cfg.mod_dim)

        # noisy latent + previous keyframe latent
        self.in_conv = nn.Conv2d(cfg.latent_ch * 2, ch[0], 3, padding=1)

        self.down_blocks = nn.ModuleList()
        self.down_attn = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        skip_ch: list[int] = [ch[0]]
        cur = ch[0]
        for lvl, c in enumerate(ch):
            blocks, attns = nn.ModuleList(), nn.ModuleList()
            for _ in range(cfg.blocks_per_level):
                blocks.append(ResBlock(cur, c, cfg.mod_dim))
                cur = c
                attns.append(self._attn_for(lvl, c))
                skip_ch.append(cur)
            self.down_blocks.append(blocks)
            self.down_attn.append(attns)
            if lvl < len(ch) - 1:
                self.downsamples.append(Downsample(cur, ch[lvl + 1]))
                cur = ch[lvl + 1]
                skip_ch.append(cur)
            else:
                self.downsamples.append(nn.Identity())

        self.mid_block1 = ResBlock(cur, cur, cfg.mod_dim)
        self.mid_attn = Attention(cur, cfg.head_dim)
        self.mid_cross = Attention(cur, cfg.head_dim, cfg.ctx_dim)
        self.mid_block2 = ResBlock(cur, cur, cfg.mod_dim)

        self.up_blocks = nn.ModuleList()
        self.up_attn = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for lvl in reversed(range(len(ch))):
            c = ch[lvl]
            blocks, attns = nn.ModuleList(), nn.ModuleList()
            for _ in range(cfg.blocks_per_level + 1):
                blocks.append(ResBlock(cur + skip_ch.pop(), c, cfg.mod_dim))
                cur = c
                attns.append(self._attn_for(lvl, c))
            self.up_blocks.append(blocks)
            self.up_attn.append(attns)
            if lvl > 0:
                self.upsamples.append(Upsample(cur, ch[lvl - 1]))
                cur = ch[lvl - 1]
            else:
                self.upsamples.append(nn.Identity())

        self.out_norm = group_norm(cur)
        self.out_conv = nn.Conv2d(cur, cfg.latent_ch, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def _attn_for(self, lvl: int, c: int) -> nn.Module:
        cfg = self.cfg
        mods: list[nn.Module] = []
        if lvl in cfg.self_attn_levels:
            mods.append(Attention(c, cfg.head_dim))
        if lvl in cfg.attn_levels:
            mods.append(Attention(c, cfg.head_dim, cfg.ctx_dim))
        return nn.Sequential(*mods) if mods else nn.Identity()

    @staticmethod
    def _apply_attn(mod: nn.Module, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        if isinstance(mod, nn.Identity):
            return x
        for m in mod:
            x = m(x, ctx) if m.is_cross else m(x)
        return x

    def forward(
        self,
        latent: torch.Tensor,        # B,4,H,W  noisy latent
        prev_latent: torch.Tensor,   # B,4,H,W  last keyframe (zeros if none)
        t: torch.Tensor,             # B,
        control: torch.Tensor,       # B,control_dim
        ctx: torch.Tensor,           # B,L,ctx_dim  cached text embedding
    ) -> torch.Tensor:
        mod = self.mod(t, control)
        h = self.in_conv(torch.cat([latent, prev_latent], dim=1))
        skips = [h]

        n_lvl = len(self.cfg.channels)
        for lvl in range(n_lvl):
            for blk, att in zip(self.down_blocks[lvl], self.down_attn[lvl]):
                h = self._apply_attn(att, blk(h, mod), ctx)
                skips.append(h)
            if lvl < n_lvl - 1:
                h = self.downsamples[lvl](h)
                skips.append(h)

        h = self.mid_block1(h, mod)
        h = self.mid_attn(h)
        h = self.mid_cross(h, ctx)
        h = self.mid_block2(h, mod)

        for i, lvl in enumerate(reversed(range(n_lvl))):
            for blk, att in zip(self.up_blocks[i], self.up_attn[i]):
                h = blk(torch.cat([h, skips.pop()], dim=1), mod)
                h = self._apply_attn(att, h, ctx)
            if lvl > 0:
                h = self.upsamples[i](h)

        return self.out_conv(nn.functional.silu(self.out_norm(h)))

    def example_inputs(self, batch: int = 1, device="cpu", dtype=torch.float32) -> tuple:
        cfg = self.cfg
        s = cfg.latent_size
        return (
            torch.randn(batch, cfg.latent_ch, s, s, device=device, dtype=dtype),
            torch.zeros(batch, cfg.latent_ch, s, s, device=device, dtype=dtype),
            torch.full((batch,), 999.0, device=device, dtype=dtype),
            torch.zeros(batch, cfg.control_dim, device=device, dtype=dtype),
            torch.randn(batch, 77, cfg.ctx_dim, device=device, dtype=dtype),
        )
