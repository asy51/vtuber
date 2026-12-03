"""Shared building blocks.

Op choice is constrained by the export target: everything here has to survive
torch -> ONNX -> ONNX Runtime Web / WebGPU. That rules out a few conveniences
(no `nn.MultiheadAttention`, no fused SDPA kernels we can't trace, no dynamic
control flow) and favours plain conv/linear/groupnorm plus explicit matmuls.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10_000.0,
                       dtype: torch.dtype | None = None) -> torch.Tensor:
    """Sinusoidal timestep features. `t` is (B,), float or long.

    Always computed in fp32 -- the sinusoid arguments span several orders of
    magnitude and lose meaningful precision in fp16 -- then cast to `dtype`
    for the consumer, which under autocast-free fp16 inference is half.
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(half, dtype=torch.float32, device=t.device)
        / half
    )
    args = t.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb.to(dtype) if dtype is not None else emb


def group_norm(ch: int, max_groups: int = 32) -> nn.GroupNorm:
    """GroupNorm with a group count that always divides `ch`."""
    g = math.gcd(ch, max_groups)
    while g > 1 and ch % g != 0:
        g -= 1
    return nn.GroupNorm(max(g, 1), ch, eps=1e-5)


class ResBlock(nn.Module):
    """Conv residual block, FiLM-modulated by the (timestep + control) vector.

    Control reaches every block through this modulation rather than through
    cross-attention, which matters for latency: expression changes at 60 Hz
    while the prompt changes every few seconds, so the cheap path carries the
    fast-moving signal and attention carries the slow-moving one.
    """

    def __init__(self, cin: int, cout: int, mod_dim: int):
        super().__init__()
        self.norm1 = group_norm(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.mod = nn.Linear(mod_dim, cout * 2)
        self.norm2 = group_norm(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        # FiLM starts as identity: scale 1, shift 0.
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)

    def forward(self, x: torch.Tensor, mod: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.mod(mod)[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + scale) + shift
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class Attention(nn.Module):
    """Multi-head attention over flattened spatial tokens.

    Doubles as self-attention (`ctx is None`) and cross-attention to the text
    embedding. Written with explicit reshapes/matmuls so the ONNX graph is
    stable across opsets.
    """

    def __init__(self, dim: int, head_dim: int, ctx_dim: int | None = None):
        super().__init__()
        # `heads` must divide `dim` exactly, so walk down from the nearest
        # count to the requested head width until it does.
        heads = max(1, round(dim / head_dim))
        while heads > 1 and dim % heads != 0:
            heads -= 1
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        kv_dim = ctx_dim if ctx_dim is not None else dim
        self.norm = group_norm(dim)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(kv_dim, dim, bias=False)
        self.to_v = nn.Linear(kv_dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim)
        self.is_cross = ctx_dim is not None
        nn.init.zeros_(self.to_out.weight)
        nn.init.zeros_(self.to_out.bias)

    def _split(self, t: torch.Tensor) -> torch.Tensor:
        b, n, _ = t.shape
        return t.view(b, n, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor | None = None) -> torch.Tensor:
        b, c, h, w = x.shape
        y = self.norm(x).view(b, c, h * w).transpose(1, 2)   # B,N,C
        kv_src = ctx if self.is_cross else y
        q = self._split(self.to_q(y))
        k = self._split(self.to_k(kv_src))
        v = self._split(self.to_v(kv_src))
        attn = torch.softmax(q @ k.transpose(-1, -2) * self.scale, dim=-1)
        o = (attn @ v).transpose(1, 2).reshape(b, h * w, c)
        o = self.to_out(o).transpose(1, 2).view(b, c, h, w)
        return x + o


class Downsample(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.op = nn.Conv2d(cin, cout, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class Upsample(nn.Module):
    """Nearest-neighbour upsample + conv.

    Deliberately not a transposed conv: `Resize` with nearest mode is both
    cheaper and better supported on the WebGPU backend than `ConvTranspose`.
    """

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class ModulationMLP(nn.Module):
    """Builds the FiLM vector from timestep + control (emotion/viseme/pose)."""

    def __init__(self, control_dim: int, mod_dim: int):
        super().__init__()
        self.t_dim = mod_dim
        self.t_proj = nn.Sequential(
            nn.Linear(mod_dim, mod_dim), nn.SiLU(), nn.Linear(mod_dim, mod_dim)
        )
        self.c_proj = nn.Sequential(
            nn.Linear(control_dim, mod_dim), nn.SiLU(), nn.Linear(mod_dim, mod_dim)
        )

    def forward(self, t: torch.Tensor, control: torch.Tensor) -> torch.Tensor:
        w_dtype = self.t_proj[0].weight.dtype
        te = self.t_proj(timestep_embedding(t, self.t_dim, dtype=w_dtype))
        return F.silu(te + self.c_proj(control.to(w_dtype)))
