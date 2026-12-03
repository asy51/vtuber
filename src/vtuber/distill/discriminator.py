"""Latent-space discriminator for the adversarial term.

Discriminating in latent space rather than pixel space is a deliberate
efficiency choice: it is 64x fewer spatial positions, it needs no decoder pass
in the training loop, and the student's output *is* a latent, so there is no
differentiable-decode requirement.

It is conditioned on the text embedding by projection (the projection-
discriminator trick) so it can penalise prompt mismatch, not just realism.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..models.blocks import group_norm


class LatentDiscriminator(nn.Module):
    def __init__(self, latent_ch: int = 4, ctx_dim: int = 384,
                 widths: tuple[int, ...] = (64, 128, 256)):
        super().__init__()
        layers: list[nn.Module] = []
        cin = latent_ch
        for w in widths:
            layers += [nn.Conv2d(cin, w, 4, stride=2, padding=1),
                       group_norm(w), nn.SiLU()]
            cin = w
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv2d(cin, 1, 3, padding=1)
        self.ctx_proj = nn.Linear(ctx_dim, cin)

    def forward(self, latent: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        h = self.body(latent)
        logits = self.head(h)
        # Projection conditioning: inner product of features with the pooled
        # text embedding, added to the unconditional logit.
        proj = self.ctx_proj(ctx.mean(1))[:, :, None, None]
        logits = logits + (h * proj).sum(dim=1, keepdim=True) / h.shape[1] ** 0.5
        return logits.flatten(1).mean(1)

    def r1_penalty(self, latent: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """R1 gradient penalty on real samples; keeps the critic from spiking."""
        latent = latent.detach().requires_grad_(True)
        logits = self(latent, ctx).sum()
        grad = torch.autograd.grad(logits, latent, create_graph=True)[0]
        return grad.pow(2).flatten(1).sum(1).mean()
