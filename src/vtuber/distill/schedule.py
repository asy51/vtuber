"""Diffusion noise schedule helpers.

Only what distillation needs: alpha/sigma lookup, the forward noising step,
and conversions between the eps-, x0- and v-parameterisations, since the
teacher and student here are trained in different ones.
"""

from __future__ import annotations

import torch


class NoiseSchedule:
    """Scaled-linear beta schedule, matching Stable Diffusion's."""

    def __init__(self, steps: int = 1000, beta_start: float = 0.00085,
                 beta_end: float = 0.012, device="cpu"):
        self.steps = steps
        betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, steps,
                               dtype=torch.float64) ** 2
        alphas_cum = torch.cumprod(1.0 - betas, dim=0)
        self.betas = betas.float().to(device)
        self.alphas_cumprod = alphas_cum.float().to(device)
        self.sqrt_alpha = alphas_cum.sqrt().float().to(device)
        self.sqrt_one_minus_alpha = (1.0 - alphas_cum).sqrt().float().to(device)

    def to(self, device) -> "NoiseSchedule":
        for k in ("betas", "alphas_cumprod", "sqrt_alpha", "sqrt_one_minus_alpha"):
            setattr(self, k, getattr(self, k).to(device))
        return self

    def _g(self, buf: torch.Tensor, t: torch.Tensor, ndim: int) -> torch.Tensor:
        out = buf[t.long()]
        return out.view(-1, *([1] * (ndim - 1)))

    def alpha(self, t: torch.Tensor, ndim: int = 4) -> torch.Tensor:
        return self._g(self.sqrt_alpha, t, ndim)

    def sigma(self, t: torch.Tensor, ndim: int = 4) -> torch.Tensor:
        return self._g(self.sqrt_one_minus_alpha, t, ndim)

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor,
                  t: torch.Tensor) -> torch.Tensor:
        return self.alpha(t, x0.dim()) * x0 + self.sigma(t, x0.dim()) * noise

    def eps_to_x0(self, x_t: torch.Tensor, eps: torch.Tensor,
                  t: torch.Tensor) -> torch.Tensor:
        a, s = self.alpha(t, x_t.dim()), self.sigma(t, x_t.dim())
        return (x_t - s * eps) / a.clamp_min(1e-8)

    def x0_to_eps(self, x_t: torch.Tensor, x0: torch.Tensor,
                  t: torch.Tensor) -> torch.Tensor:
        a, s = self.alpha(t, x_t.dim()), self.sigma(t, x_t.dim())
        return (x_t - a * x0) / s.clamp_min(1e-8)
