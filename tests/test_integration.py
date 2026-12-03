"""Full-stack tests: the wiring in `runtime.build`, all drivers live."""

import numpy as np
import pytest
import torch

from vtuber.runtime.build import build_avatar

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _drive(av, frames: int, sr: int = 16000):
    for i in range(frames):
        t = np.arange(320) / sr
        av.mic.push_audio((np.sin(2 * np.pi * 160 * t) * 0.3).astype(np.float32))
        av.webcam.push_blendshapes(
            {"eyeBlinkLeft": 1.0 if i % 45 < 3 else 0.0, "mouthSmileLeft": 0.6},
            head=(10.0, 2.0, 0.0),
        )
        av.tick(1 / 60)


def test_build_avatar_cpu_runs_all_drivers():
    av = build_avatar("midrange", device="cpu", dtype=torch.float32, cuda_graphs=False)
    _drive(av, 20)
    assert av.engine.stats.frames == 20
    assert av.engine.stats.keyframes >= 1
    # mic owns visemes; webcam owns pose
    assert av.engine.state.get("viseme").sum() > 0
    assert abs(av.engine.state.get("pose")[0]) > 0.1


def test_prewarm_covers_the_whole_emotion_atlas():
    av = build_avatar("midrange", device="cpu", dtype=torch.float32,
                      cuda_graphs=False, prewarm=True)
    assert all(av.prompt.cache.contains(t) for t in av.prompt.emotion_atlas())


def test_emotion_change_hits_the_atlas_not_the_encoder():
    av = build_avatar("midrange", device="cpu", dtype=torch.float32, cuda_graphs=False)
    before = av.prompt.cache.misses
    av.hotkeys.inject("2")               # joy
    _drive(av, 90)
    assert av.prompt.changes >= 1
    assert av.prompt.cache.misses == before, "emotion change cost an encoder pass"


def test_identity_swap_encodes_once_and_crossfades():
    av = build_avatar("midrange", device="cpu", dtype=torch.float32, cuda_graphs=False)
    av.tick(1 / 60)
    before = av.prompt.cache.misses
    av.prompt.set_identity("anime vampire girl, dark hair, gothic dress")
    assert av.prompt.cache.misses == before + 1
    assert av.prompt.fading
    for _ in range(int(av.prompt.crossfade * 60) + 6):
        av.tick(1 / 60)
    assert not av.prompt.fading


def test_chat_event_becomes_an_expiring_prompt_layer():
    av = build_avatar("midrange", device="cpu", dtype=torch.float32, cuda_graphs=False)
    av.chat.push_event("raid")
    av.bus.poll(1 / 60)
    av.tick(1 / 60)
    assert "speed lines" in av.prompt.text
    for _ in range(int(9.0 * 60)):        # raid ttl is 8s
        av.tick(1 / 60)
    assert "speed lines" not in av.prompt.text


@cuda
def test_full_stack_holds_the_frame_budget():
    av = build_avatar("balanced", device="cuda", dtype=torch.float16, cuda_graphs=True)
    assert av.engine.graphed
    _drive(av, 60)
    av.engine.stats = type(av.engine.stats)()
    _drive(av, 300)
    s = av.engine.stats.summary(av.cfg.budget.frame_period_ms)
    assert s["keyframe_ms_p50"] < av.cfg.budget.frame_period_ms
    assert s["overrun_pct"] < 1.0


def test_idle_prewarm_moves_encodes_onto_warp_ticks():
    """The atlas is only valid while the non-expression layers hold still, so
    a chat event invalidates it and emotion changes start costing encoder
    passes on keyframes again. Re-warming on warp ticks reclaims that."""
    av = build_avatar("midrange", device="cpu", dtype=torch.float32, cuda_graphs=False)
    av.chat.push_event("subscribe")        # invalidates every atlas entry
    av.bus.poll(1 / 60)
    av.tick(1 / 60)
    before = av.engine.stats.prewarm_encodes
    for _ in range(120):
        av.tick(1 / 60)
    assert av.engine.stats.prewarm_encodes > before
    # and only ever on the cheap tick
    assert av.engine.stats.prewarm_encodes <= av.engine.stats.warps


def test_idle_prewarm_can_be_disabled():
    av = build_avatar("midrange", device="cpu", dtype=torch.float32,
                      cuda_graphs=False)
    av.engine.idle_prewarm = False
    av.chat.push_event("subscribe")
    av.bus.poll(1 / 60)
    for _ in range(60):
        av.tick(1 / 60)
    assert av.engine.stats.prewarm_encodes == 0
