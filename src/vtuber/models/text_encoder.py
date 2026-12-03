"""Distilled text tower for prompt-driven identity.

This is the component that makes "any character from a text prompt" affordable
despite a 16.67 ms frame budget: it is **not** on the per-frame path. It runs
only when the prompt string actually changes, which in practice is every few
seconds, and the runtime caches and interpolates its output. A keyframe tick
reads a cached (B,77,ctx_dim) tensor and never touches this module.

Distilled from CLIP ViT-L/14's text tower (SD 1.5's conditioner) by matching
per-token hidden states, with the width projected down from 768 to 384.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import TextEncoderConfig


class _Block(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(width)
        self.heads = heads
        self.head_dim = width // heads
        self.qkv = nn.Linear(width, width * 3)
        self.proj = nn.Linear(width, width)
        self.ln2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width)
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        shape = (b, n, self.heads, self.head_dim)
        q = q.view(shape).transpose(1, 2)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)
        att = q @ k.transpose(-1, -2) * self.head_dim ** -0.5 + mask
        o = (torch.softmax(att, dim=-1) @ v).transpose(1, 2).reshape(b, n, c)
        x = x + self.proj(o)
        return x + self.mlp(self.ln2(x))


class TinyTextEncoder(nn.Module):
    def __init__(self, cfg: TextEncoderConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or TextEncoderConfig()
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.width)
        self.pos_emb = nn.Parameter(torch.zeros(1, cfg.max_len, cfg.width))
        self.blocks = nn.ModuleList([_Block(cfg.width, cfg.heads) for _ in range(cfg.layers)])
        self.ln_final = nn.LayerNorm(cfg.width)
        # Causal mask, as in CLIP. Registered so it travels with the export.
        mask = torch.full((cfg.max_len, cfg.max_len), float("-inf")).triu(1)
        self.register_buffer("causal_mask", mask[None, None], persistent=False)
        nn.init.normal_(self.pos_emb, std=0.01)
        nn.init.normal_(self.token_emb.weight, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens (B,77) int64 -> context (B,77,width)."""
        n = tokens.shape[1]
        x = self.token_emb(tokens) + self.pos_emb[:, :n]
        mask = self.causal_mask[:, :, :n, :n]
        for blk in self.blocks:
            x = blk(x, mask)
        return self.ln_final(x)

    def example_inputs(self, batch: int = 1, device="cpu") -> tuple:
        # Must respect the actual table size: after vocabulary pruning this
        # encoder may have only a few hundred rows, and a hardcoded ceiling
        # would index out of range.
        hi = min(1000, self.cfg.vocab_size)
        return (torch.randint(0, hi, (batch, self.cfg.max_len),
                              device=device, dtype=torch.long),)

    @property
    def embedding_params(self) -> int:
        """Token embedding dominates the parameter count but not the FLOPs.

        Worth reporting separately: it quantises to int8 cleanly and, for a
        fixed set of prompts, can be pruned to the tokens actually reachable.
        """
        return self.token_emb.weight.numel()
