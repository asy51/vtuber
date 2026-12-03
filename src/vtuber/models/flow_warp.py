"""In-between frame generator: the thing that actually buys us 60 fps.

On a warp tick we do *not* run the UNet or the decoder. Instead we predict, at
latent resolution, a motion field plus a blend mask, upsample them, and
resample the last decoded RGB frame. Facial motion between two frames 16 ms
apart is smooth and low-frequency, so a 32x32 flow field upsampled to 256x256
loses almost nothing -- and it costs ~0.35 GFLOPs instead of ~8.

The RGB residual head exists for what flow genuinely cannot do: teeth and
tongue appearing inside an opening mouth, and eyelids crossing the eye. Those
are disocclusions, where there is no source pixel to resample.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import FlowConfig
from .blocks import ModulationMLP, group_norm
from .tiny_decoder import PlainResBlock


class FlowWarpNet(nn.Module):
    """Predicts (flow, mask, rgb_residual) for one in-between frame.

    Conditioned on the previous keyframe latent and on *both* control vectors,
    so it knows where the face was and where the expression is heading. Phase
    within the keyframe interval is passed as a scalar so one net can produce
    every in-between position rather than a fixed count.
    """

    def __init__(self, cfg: FlowConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or FlowConfig()
        c = cfg.channels
        # control_prev, control_now and the phase scalar
        self.mod = ModulationMLP(cfg.control_dim * 2 + 1, c)
        self.in_conv = nn.Conv2d(cfg.latent_ch, c, 3, padding=1)
        self.blocks = nn.ModuleList(
            [_ModResBlock(c, c, c) for _ in range(cfg.n_blocks)]
        )
        self.flow_head = nn.Conv2d(c, 2, 3, padding=1)
        self.mask_head = nn.Conv2d(c, 1, 3, padding=1)
        # RGB residual predicted at refine_size, then upsampled to full res.
        self.refine = nn.Sequential(
            nn.Conv2d(c, cfg.refine_ch, 3, padding=1),
            nn.SiLU(),
            PlainResBlock(cfg.refine_ch, cfg.refine_ch),
            nn.Conv2d(cfg.refine_ch, 3, 3, padding=1),
        )
        # Start as an exact identity warp: zero flow, zero residual, mask=1.
        for head in (self.flow_head, self.refine[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        nn.init.zeros_(self.mask_head.weight)
        nn.init.constant_(self.mask_head.bias, 8.0)  # sigmoid ~= 0.9997: identity at init

    def forward(
        self,
        prev_latent: torch.Tensor,    # B,4,s,s
        control_prev: torch.Tensor,   # B,control_dim
        control_now: torch.Tensor,    # B,control_dim
        phase: torch.Tensor,          # B,  in [0,1) within the keyframe interval
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cond = torch.cat([control_prev, control_now, phase[:, None]], dim=1)
        mod = self.mod(torch.zeros_like(phase), cond)
        h = self.in_conv(prev_latent)
        for blk in self.blocks:
            h = blk(h, mod)
        flow = self.flow_head(h)
        mask = torch.sigmoid(self.mask_head(h))
        r = F.interpolate(h, size=(self.cfg.refine_size, self.cfg.refine_size),
                          mode="nearest")
        residual = torch.tanh(self.refine(r))
        return flow, mask, residual

    def example_inputs(self, batch: int = 1, device="cpu", dtype=torch.float32) -> tuple:
        cfg = self.cfg
        s = cfg.latent_size
        return (
            torch.randn(batch, cfg.latent_ch, s, s, device=device, dtype=dtype),
            torch.zeros(batch, cfg.control_dim, device=device, dtype=dtype),
            torch.zeros(batch, cfg.control_dim, device=device, dtype=dtype),
            torch.zeros(batch, device=device, dtype=dtype),
        )


class _ModResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, mod_dim: int):
        super().__init__()
        self.norm1 = group_norm(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.mod = nn.Linear(mod_dim, cout * 2)
        self.norm2 = group_norm(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        nn.init.zeros_(self.conv2.weight); nn.init.zeros_(self.conv2.bias)
        nn.init.zeros_(self.mod.weight); nn.init.zeros_(self.mod.bias)

    def forward(self, x: torch.Tensor, mod: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.mod(mod)[:, :, None, None].chunk(2, dim=1)
        h = self.conv2(F.silu(self.norm2(h) * (1.0 + scale) + shift))
        return h + self.skip(x)


def apply_warp(
    prev_rgb: torch.Tensor,   # B,3,H,W  last decoded frame, [-1,1]
    flow: torch.Tensor,       # B,2,s,s  latent-res motion field, in latent px
    mask: torch.Tensor,       # B,1,s,s  1 = trust the warp, 0 = trust residual
    residual: torch.Tensor,   # B,3,r,r  disocclusion fill, [-1,1]
) -> torch.Tensor:
    """Resample `prev_rgb` by the upsampled flow and blend in the residual.

    Kept as a free function of plain ops so it can be traced into the ONNX
    graph (GridSample, opset >= 16) or reimplemented as a WGSL shader.
    """
    b, _, h, w = prev_rgb.shape
    flow_full = F.interpolate(flow, size=(h, w), mode="bilinear", align_corners=False)
    # Flow is in latent pixels; convert to normalised [-1,1] grid offsets.
    s = flow.shape[-1]
    off_x = flow_full[:, 0].float() * (2.0 / s)
    off_y = flow_full[:, 1].float() * (2.0 / s)

    # Pixel-*centre* coordinates, to match align_corners=False. Using
    # linspace(-1, 1) here instead would offset the identity grid by half a
    # pixel and softly blur every warp tick.
    #
    # Built in fp32 regardless of the model dtype, for two reasons: the ONNX
    # tracer fails on a half-dtype `arange` ("tensor does not have a device"),
    # and sampling coordinates deserve more mantissa than fp16 has -- an error
    # of half a pixel here is visible, while the same relative error in a
    # feature map is not.
    ys, xs = torch.meshgrid(
        (torch.arange(h, device=prev_rgb.device, dtype=torch.float32) + 0.5) * (2.0 / h) - 1.0,
        (torch.arange(w, device=prev_rgb.device, dtype=torch.float32) + 0.5) * (2.0 / w) - 1.0,
        indexing="ij",
    )
    grid = torch.stack([xs + off_x, ys + off_y], dim=-1).expand(b, h, w, 2)
    warped = F.grid_sample(prev_rgb, grid.to(prev_rgb.dtype), mode="bilinear",
                           padding_mode="border", align_corners=False)

    mask_full = F.interpolate(mask, size=(h, w), mode="bilinear", align_corners=False)
    res_full = F.interpolate(residual, size=(h, w), mode="bilinear", align_corners=False)
    return (warped * mask_full + res_full * (1.0 - mask_full)).clamp(-1.0, 1.0)
