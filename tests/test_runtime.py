"""Engine, export and distillation tests.

CUDA-dependent tests skip cleanly so the suite still runs on CPU-only boxes.
"""

import json
import statistics

import pytest
import torch

from vtuber.config import get_config
from vtuber.runtime.engine import AvatarEngine

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_engine_first_tick_is_a_keyframe():
    """Nothing to warp from, so frame 0 must diffuse."""
    eng = AvatarEngine(get_config("midrange"), device="cpu", dtype=torch.float32,
                       cuda_graphs=False)
    _, stats = eng.tick()
    assert stats.kind == "keyframe"


def test_engine_tick_mix_matches_keyframe_rate():
    cfg = get_config("midrange")
    eng = AvatarEngine(cfg, device="cpu", dtype=torch.float32, cuda_graphs=False)
    eng.run(61)                                  # ~1 second at 60 fps
    expected = cfg.budget.keyframe_hz
    assert abs(eng.stats.keyframes - expected) <= 2
    assert eng.stats.warps == eng.stats.frames - eng.stats.keyframes


def test_frame_output_range_and_dtype():
    eng = AvatarEngine(get_config("midrange"), device="cpu", dtype=torch.float32,
                       cuda_graphs=False)
    frame, _ = eng.tick()
    assert frame.min() >= -1.0 and frame.max() <= 1.0
    img = eng.to_uint8(frame)
    assert img.dtype.name == "uint8"
    assert img.shape == (get_config("midrange").image_size,) * 2 + (3,)


def test_noise_persistence_correlates_consecutive_keyframes():
    """Independent noise per keyframe is what makes an avatar boil."""
    eng = AvatarEngine(get_config("midrange"), device="cpu", dtype=torch.float32,
                       cuda_graphs=False, noise_persistence=0.9)
    first = eng._rotate_noise().clone()
    second = eng._rotate_noise().clone()
    corr = torch.corrcoef(torch.stack([first.flatten(), second.flatten()]))[0, 1]
    assert corr > 0.8
    assert abs(second.std() - 1.0) < 0.1          # rotation preserves variance


@cuda
def test_cuda_graphs_match_eager_output():
    """Graph capture must not change results, only latency."""
    cfg = get_config("midrange")
    torch.manual_seed(0)
    a = AvatarEngine(cfg, device="cuda", dtype=torch.float16, cuda_graphs=False, seed=7)
    torch.manual_seed(0)
    b = AvatarEngine(cfg, device="cuda", dtype=torch.float16, cuda_graphs=True, seed=7)
    assert b.graphed
    b.unet.load_state_dict(a.unet.state_dict())
    b.decoder.load_state_dict(a.decoder.state_dict())
    fa, _ = a.tick()
    fb, _ = b.tick()
    assert (fa - fb).abs().max() < 1e-2


@cuda
def test_cuda_graphs_hold_the_frame_budget():
    cfg = get_config("balanced")
    eng = AvatarEngine(cfg, device="cuda", dtype=torch.float16, cuda_graphs=True)
    eng.run(60)
    eng.stats = type(eng.stats)()
    eng.run(300)
    s = eng.stats.summary(cfg.budget.frame_period_ms)
    assert s["keyframe_ms_p50"] < cfg.budget.frame_period_ms
    assert s["overrun_pct"] < 1.0


def test_governor_reduces_keyframe_rate_under_overrun():
    eng = AvatarEngine(get_config("midrange"), device="cpu", dtype=torch.float32,
                       cuda_graphs=False)
    start = eng.keyframe_hz
    eng.stats.keyframe_ms = [999.0] * 8          # simulate sustained overrun
    eng._maybe_govern()
    assert eng.keyframe_hz < start
    assert eng.stats.governor_events == 1


def test_onnx_export_round_trips(tmp_path):
    from vtuber.export.onnx_export import export_all
    graphs = export_all("midrange", tmp_path, verify_graphs=True, fp16=False)
    by_name = {g.name: g for g in graphs}
    # The warp graph's GridSample must be bit-exact; conv stacks accumulate.
    assert by_name["warp"].max_abs_err == 0.0
    assert by_name["keyframe"].max_abs_err < 0.05
    assert by_name["text"].max_abs_err < 1e-4

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["control_dim"] == get_config("midrange").control.dim
    assert manifest["image_size"] == get_config("midrange").image_size
    assert (tmp_path / "vocab.json").exists()


def test_onnx_fp16_export_succeeds(tmp_path):
    """Regression: a half-dtype `arange` in apply_warp broke fp16 tracing."""
    from vtuber.export.onnx_export import export_warp
    g = export_warp(get_config("midrange"), tmp_path, fp16=True)
    assert g.size_mb > 0


@cuda
def test_decoder_stage_descends():
    from vtuber.distill.stages import DecoderStage, StageConfig
    from vtuber.distill.teacher import SyntheticTeacher
    cfg = get_config("midrange")
    teacher = SyntheticTeacher(cfg=cfg, device="cuda", dtype=torch.float32)
    st = DecoderStage(teacher, cfg, StageConfig(batch_size=4, device="cuda",
                                                dtype=torch.float32))
    h = st.fit(60)
    assert statistics.fmean([x["loss"] for x in h[-8:]]) < \
           statistics.fmean([x["loss"] for x in h[:8]]) * 0.7


@cuda
def test_unet_stage_learns_a_fixed_mapping():
    """Overfit one identity: proves the FiLM control path and prev_latent
    conditioning can actually carry information."""
    from vtuber.distill.stages import UNetStage, UNetStageConfig
    from vtuber.distill.teacher import SyntheticTeacher
    cfg = get_config("midrange")
    teacher = SyntheticTeacher(cfg=cfg, device="cuda", dtype=torch.float32)
    sc = UNetStageConfig(batch_size=4, device="cuda", dtype=torch.float32,
                         warmup_steps=10 ** 9, lr=3e-4)
    st = UNetStage(teacher, cfg, sc)
    st.sampler.identities = st.sampler.identities[:1]
    st.sampler.p_blend = 0.0
    st.sampler.p_same = 1.0
    h = st.fit(200)
    last = statistics.fmean([x["regress"] for x in h[-10:]])
    # E|N(0,1)| = 0.798 is the floor for an unlearnable target.
    assert last < 0.4, f"regression stalled at {last:.3f}; control path not learning"


@cuda
def test_dmd_stays_numerically_bounded():
    """Regression: sampling the critic's timestep from the full schedule hits
    sigma(0)~0.003, the eps conversion explodes, and the critic loss runs to
    ~37 and drags the generator with it."""
    from vtuber.distill.stages import UNetStage, UNetStageConfig
    from vtuber.distill.teacher import SyntheticTeacher
    cfg = get_config("midrange")
    teacher = SyntheticTeacher(cfg=cfg, device="cuda", dtype=torch.float32)
    sc = UNetStageConfig(batch_size=2, device="cuda", dtype=torch.float32,
                         warmup_steps=5, lr=1e-4)
    st = UNetStage(teacher, cfg, sc)
    h = st.fit(60)
    post = [x for x in h if "critic" in x]
    assert post, "DMD never activated"
    assert all(x["loss_g"] == x["loss_g"] for x in h), "non-finite generator loss"
    assert statistics.fmean([x["critic"] for x in post[-10:]]) < 5.0


@cuda
def test_flow_stage_refuses_degenerate_source():
    """An untrained keyframe model emits one frame for every control vector;
    training the flow net on that silently yields a no-op."""
    from vtuber.distill.stages import FlowStage, FlowStageConfig
    from vtuber.models.tiny_decoder import TinyDecoder
    from vtuber.models.tiny_unet import TinyUNet
    cfg = get_config("midrange")
    st = FlowStage(TinyUNet(cfg.unet), TinyDecoder(cfg.decoder), cfg,
                   FlowStageConfig(batch_size=2, device="cuda", dtype=torch.float32))
    with pytest.raises(RuntimeError, match="no motion to learn"):
        st.step()
