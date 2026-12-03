"""Shape, budget and numerical-invariant tests for the model components."""

import pytest
import torch

from vtuber.bench.flops import profile_all
from vtuber.config import DEVICE_PROFILES, PRESETS, get_config
from vtuber.models.flow_warp import FlowWarpNet, apply_warp
from vtuber.models.text_encoder import TinyTextEncoder
from vtuber.models.tiny_decoder import TinyDecoder
from vtuber.models.tiny_unet import TinyUNet

ALL = sorted(PRESETS)


@pytest.mark.parametrize("preset", ALL)
def test_shapes(preset):
    cfg = get_config(preset)
    u, d, f = TinyUNet(cfg.unet), TinyDecoder(cfg.decoder), FlowWarpNet(cfg.flow)
    s = cfg.unet.latent_size
    with torch.no_grad():
        lat = u(*u.example_inputs())
        rgb = d(*d.example_inputs(latent_size=s))
        flow, mask, res = f(*f.example_inputs())
    assert lat.shape == (1, cfg.unet.latent_ch, s, s)
    assert rgb.shape == (1, 3, cfg.image_size, cfg.image_size)
    assert flow.shape == (1, 2, s, s) and mask.shape == (1, 1, s, s)


@pytest.mark.parametrize("preset", ["balanced", "midrange"])
def test_within_flop_budget(preset):
    """The phone-targeted presets must respect their declared ceilings."""
    for c in profile_all(preset):
        assert c.within_budget, f"{c.name} {c.gflops:.2f} > {c.budget_gflops} GF"


@pytest.mark.parametrize("preset", ["balanced", "midrange"])
def test_keyframe_fits_flagship_frame(preset):
    cfg = get_config(preset)
    costs = profile_all(preset)
    kf = sum(c.gflops for c in costs if "keyframe" in c.name)
    ms = kf / DEVICE_PROFILES["phone-flagship"].tflops_sustained
    assert ms <= cfg.budget.frame_period_ms, f"keyframe {ms:.1f}ms exceeds frame period"


def test_warp_is_identity_at_init():
    """Zero flow, zero residual, mask~1 must reproduce the input frame."""
    cfg = get_config()
    d, f = TinyDecoder(cfg.decoder).eval(), FlowWarpNet(cfg.flow).eval()
    with torch.no_grad():
        img = d(*d.example_inputs(latent_size=cfg.unet.latent_size))
        flow, mask, res = f(*f.example_inputs())
        out = apply_warp(img, flow, mask, res)
    assert (out - img).abs().max() < 1e-3


def test_warp_flow_scale_is_exact():
    """One latent pixel of flow must shift the image by exactly f8 pixels.

    Guards the grid construction: an align_corners mismatch or a wrong
    normalisation constant shows up here and nowhere else.
    """
    cfg = get_config()
    d = TinyDecoder(cfg.decoder).eval()
    f = FlowWarpNet(cfg.flow).eval()
    with torch.no_grad():
        img = d(*d.example_inputs(latent_size=cfg.unet.latent_size))
        flow, mask, res = f(*f.example_inputs())
        shifted = apply_warp(img, torch.ones_like(flow),
                             torch.ones_like(mask), torch.zeros_like(res))
    assert torch.allclose(shifted[:, :, :-8, :-8], img[:, :, 8:, 8:], atol=1e-5)


def test_attention_heads_divide_channels():
    """Head count must divide width exactly for every preset."""
    from vtuber.models.blocks import Attention
    for dim in (64, 96, 128, 176, 192, 256, 264, 288, 384):
        a = Attention(dim, 48)
        assert a.heads * a.head_dim == dim


def test_timestep_embedding_dtype_follows_weights():
    """fp16 inference must not trip over an fp32 sinusoid table."""
    cfg = get_config()
    u = TinyUNet(cfg.unet).half().eval()
    with torch.no_grad():
        out = u(*u.example_inputs(dtype=torch.float16))
    assert out.dtype == torch.float16


def test_pruned_text_encoder_example_inputs_in_range():
    """A pruned table has few rows; example inputs must respect that."""
    from vtuber.export.prune import prune_text_encoder
    enc = TinyTextEncoder(get_config().text)
    pruned, vocab = prune_text_encoder(enc, set(range(40)))
    with torch.no_grad():
        out = pruned(*pruned.example_inputs())
    assert out.shape[-1] == enc.cfg.width
    assert vocab.size == 41            # 40 kept + UNK
    assert pruned.token_emb.weight.shape[0] == 41
