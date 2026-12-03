"""Loss functions for the distillation stages.

The important one is `dmd_loss`. Plain regression onto teacher outputs (the
LCM-style objective) is stable but mode-averages: a single-step student trained
only that way produces the blurry mean of everything the teacher might have
drawn. Distribution matching instead pushes the student's *output
distribution* toward the teacher's, using the difference between two scores --
the frozen teacher's and a learned score of the student's own output -- as the
gradient. That is what recovers sharpness at one step.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .schedule import NoiseSchedule


def charbonnier(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Smooth L1 variant. Less willing than L2 to blur over an outlier."""
    return torch.sqrt((x - y) ** 2 + eps * eps).mean()


def multiscale_l1(x: torch.Tensor, y: torch.Tensor, scales: int = 3) -> torch.Tensor:
    """L1 over a pyramid: penalises structure, not just per-pixel error."""
    loss = F.l1_loss(x, y)
    for _ in range(scales - 1):
        x = F.avg_pool2d(x, 2)
        y = F.avg_pool2d(y, 2)
        loss = loss + F.l1_loss(x, y)
    return loss / scales


def gradient_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Matches image gradients. The cheap stand-in for a perceptual loss.

    Without this the tiny decoder learns to satisfy L1 by going soft; matching
    gradients forces it to keep edges, which is most of what "looks sharp"
    means at 256px.
    """
    dx = lambda t: t[..., :, 1:] - t[..., :, :-1]
    dy = lambda t: t[..., 1:, :] - t[..., :-1, :]
    return F.l1_loss(dx(x), dx(y)) + F.l1_loss(dy(x), dy(y))


def flow_smoothness(flow: torch.Tensor, image: torch.Tensor | None = None,
                    edge_weight: float = 10.0) -> torch.Tensor:
    """First-order smoothness, optionally edge-aware.

    Facial motion is piecewise smooth, and an unregularised flow field happily
    produces per-pixel noise that reconstructs the training pair and tears on
    anything else. Edge-awareness lets discontinuities sit where the image
    already has them (jaw line, hair edge) instead of smearing across them.
    """
    dx = flow[..., :, 1:] - flow[..., :, :-1]
    dy = flow[..., 1:, :] - flow[..., :-1, :]
    if image is None:
        return dx.abs().mean() + dy.abs().mean()
    img = F.interpolate(image, size=flow.shape[-2:], mode="bilinear", align_corners=False)
    wx = torch.exp(-edge_weight * (img[..., :, 1:] - img[..., :, :-1]).abs().mean(1, keepdim=True))
    wy = torch.exp(-edge_weight * (img[..., 1:, :] - img[..., :-1, :]).abs().mean(1, keepdim=True))
    return (dx.abs() * wx).mean() + (dy.abs() * wy).mean()


def hinge_d_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    return (F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean()) * 0.5


def hinge_g_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    return -fake_logits.mean()


def cosine_token_loss(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """Per-token direction matching, for text-encoder distillation.

    Cross-attention consumes directions far more than magnitudes, so cosine is
    the objective that matters; a small MSE term keeps the scale in range so
    the UNet's learned attention temperature stays valid.
    """
    cos = 1.0 - F.cosine_similarity(student, teacher, dim=-1).mean()
    scale = F.mse_loss(student.norm(dim=-1), teacher.norm(dim=-1))
    return cos + 0.1 * scale


def dmd_loss(
    x0_student: torch.Tensor,
    *,
    real_score,            # callable(x_t, t, ctx) -> eps, frozen teacher
    fake_score,            # callable(x_t, t, ctx) -> eps, trainable critic
    ctx: torch.Tensor,
    schedule: NoiseSchedule,
    t_min: int = 20,
    t_max: int = 980,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Distribution-matching gradient for a one-step student.

    Returns a surrogate loss whose gradient w.r.t. `x0_student` equals the DMD
    gradient. We implement it as an MSE against a detached target rather than
    by injecting the gradient directly, which keeps it composable with the
    other losses and with gradient scaling.
    """
    b = x0_student.shape[0]
    t = torch.randint(t_min, t_max, (b,), device=x0_student.device)
    noise = torch.randn_like(x0_student)

    with torch.no_grad():
        x_t = schedule.add_noise(x0_student, noise, t)
        eps_real = real_score(x_t, t, ctx)
        eps_fake = fake_score(x_t, t, ctx)
        x0_real = schedule.eps_to_x0(x_t, eps_real, t)
        x0_fake = schedule.eps_to_x0(x_t, eps_fake, t)
        grad = x0_fake - x0_real
        # Per-sample normalisation: the raw gradient magnitude varies by
        # orders of magnitude across t, which otherwise makes the loss
        # scale a function of the timestep lottery.
        norm = grad.abs().mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-4)
        grad = grad / norm
        target = (x0_student - grad).detach()

    loss = 0.5 * F.mse_loss(x0_student, target)
    return loss, {
        "dmd_grad_norm": float(grad.abs().mean()),
        "dmd_t_mean": float(t.float().mean()),
    }


def fake_score_loss(
    fake_score,
    x0_student: torch.Tensor,
    ctx: torch.Tensor,
    schedule: NoiseSchedule,
    t_min: int = 20,
    t_max: int = 980,
) -> torch.Tensor:
    """Train the critic to be the true score of the student's distribution.

    Ordinary denoising loss, but on *student* samples -- the critic has to
    track a distribution that moves every step, which is why it gets its own
    optimiser and usually a few updates per generator update.

    `t` is restricted to the same interior range `dmd_loss` uses, and that is
    not cosmetic. Our networks predict x0, so using one as a score function
    means converting through `x0_to_eps`, which divides by sigma(t). At t=0
    sigma is ~0.003, the converted eps explodes by ~300x, and the critic loss
    runs away (observed: MSE ~37 instead of ~1) and drags the generator with
    it. Both endpoints of the schedule are numerically useless here.
    """
    x0 = x0_student.detach()
    b = x0.shape[0]
    t = torch.randint(t_min, t_max, (b,), device=x0.device)
    noise = torch.randn_like(x0)
    x_t = schedule.add_noise(x0, noise, t)
    return F.mse_loss(fake_score(x_t, t, ctx), noise)
