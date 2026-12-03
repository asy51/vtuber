"""Control-path tests: smoothing, fusion, and prompt scheduling."""

import numpy as np
import torch

from vtuber.config import get_config
from vtuber.control.bus import ControlBus
from vtuber.control.drivers.chat import ChatDriver
from vtuber.control.drivers.hotkey import HotkeyDriver
from vtuber.control.drivers.mic import MicDriver
from vtuber.control.drivers.webcam import WebcamDriver
from vtuber.control.prompt import PromptScheduler, slerp
from vtuber.control.state import ControlState


def _enc(text):
    g = torch.Generator().manual_seed(abs(hash(text)) % (2 ** 31))
    return torch.randn(1, 77, 384, generator=g)


def test_resting_state_initialises_both_simplexes():
    """Regression: group offsets. `viseme.index('sil')` is 0 *within* the
    viseme group, and writing it at absolute index 0 silently sets an emotion
    channel instead, leaving visemes all-zero."""
    v = ControlState().vector()
    assert np.isclose(v[0:10].sum(), 1.0)
    assert np.isclose(v[10:20].sum(), 1.0)


def test_lowpass_reaches_one_tau():
    st = ControlState()
    st.set_target("emotion", np.eye(10, dtype=np.float32)[1])
    tau = st.smoothing.emotion_tau
    dt = 1 / 60
    for _ in range(int(tau / dt)):
        st.step(dt)
    name, score = st.dominant_emotion()
    assert name == "joy"
    assert 0.55 < score < 0.70          # 1 - 1/e = 0.632


def test_smoothing_is_framerate_independent():
    a, b = ControlState(), ControlState()
    tgt = np.eye(10, dtype=np.float32)[1]
    a.set_target("emotion", tgt)
    b.set_target("emotion", tgt)
    for _ in range(10):
        a.step(0.01)
    b.step(0.1)
    assert np.abs(a.value[:20] - b.value[:20]).max() < 1e-6


def test_hotkey_outbids_chat_then_decays():
    st = ControlState()
    bus = ControlBus(st)
    chat = bus.add(ChatDriver())
    hk = bus.add(HotkeyDriver())
    for m in ["lmao amazing", "pog", "haha love it", "gg"]:
        chat.push_message(m)
    for _ in range(90):
        bus.poll(1 / 60); st.step(1 / 60)
    assert st.dominant_emotion()[0] == "joy"

    hk.inject("4")                       # anger
    for _ in range(60):
        bus.poll(1 / 60); st.step(1 / 60)
    assert st.dominant_emotion()[0] == "anger"

    for _ in range(300):                 # hold + decay elapse
        bus.poll(1 / 60); st.step(1 / 60)
    assert st.dominant_emotion()[0] == "joy"


def test_bus_rejects_wrong_sized_bid():
    import pytest
    st = ControlState()
    bus = ControlBus(st)

    class Bad:
        name, enabled = "bad", True
        def poll(self, dt):
            from vtuber.control.bus import DriverUpdate
            return DriverUpdate().bid("emotion", np.zeros(3, dtype=np.float32))

    bus.add(Bad())
    with pytest.raises(ValueError):
        bus.poll(1 / 60)


def test_webcam_pose_mapping_and_breath():
    st = ControlState()
    bus = ControlBus(st)
    cam = bus.add(WebcamDriver())
    cam.push_blendshapes({"eyeBlinkLeft": 1.0}, head=(17.5, 0.0, 0.0))
    for _ in range(120):
        bus.poll(1 / 60); st.step(1 / 60)
    pose = st.get("pose")
    assert abs(pose[0] - 0.5) < 0.05          # yaw 17.5 / 35 range
    assert pose[5] > 0.9                       # blink_l


def test_mic_viseme_discrimination():
    sr = 16000
    mic = MicDriver(sample_rate=sr)
    axes = get_config().control.viseme
    t = np.arange(320) / sr

    sil, _ = mic.estimator(np.zeros(320, dtype=np.float32), axes)
    assert axes[int(np.argmax(sil))] == "sil"

    back = (np.sin(2 * np.pi * 140 * t) * 0.3).astype(np.float32)
    v, _ = mic.estimator(back, axes)
    assert axes[int(np.argmax(v))] in ("U", "O")

    rng = np.random.RandomState(0)
    fric = (rng.randn(320) * 0.15).astype(np.float32)
    v, _ = mic.estimator(fric, axes)
    assert axes[int(np.argmax(v))] == "FV"


def test_prompt_atlas_prewarm_makes_emotion_switch_free():
    calls = []

    def enc(text):
        calls.append(text)
        return _enc(text)

    ps = PromptScheduler("silver twin-tail anime girl", enc)
    while ps.prewarm(budget=4):
        pass
    before = len(calls)

    st = ControlState()
    st.set_target("emotion", np.eye(10, dtype=np.float32)[1])
    for _ in range(120):
        st.step(1 / 60)
        ps.update(1 / 60, st)

    assert ps.changes == 1
    assert len(calls) == before          # served entirely from the atlas


def test_prompt_hysteresis_blocks_flapping():
    ps = PromptScheduler("a girl", _enc)
    st = ControlState()
    start = ps.changes
    contested = np.zeros(10, dtype=np.float32)
    contested[1] = contested[2] = 0.5
    for _ in range(600):
        st.set_target("emotion", contested)
        st.step(1 / 60)
        ps.update(1 / 60, st)
    assert ps.changes == start


def test_prompt_layer_ttl_runs_on_scheduler_time():
    """Regression, twice over: PromptLayer once read time.monotonic() directly
    (so TTLs ignored any injected clock), and the scheduler itself once used a
    wall clock while being handed `dt` (so TTLs drifted from frame time)."""
    ps = PromptScheduler("a girl", _enc)
    st = ControlState()
    ps.schedule(at=1.0, layer="event", text="confetti", ttl=0.5)
    fired = expired = None
    for i in range(180):
        st.step(1 / 60)
        ps.update(1 / 60, st)
        if fired is None and "confetti" in ps.text:
            fired = i
        elif fired is not None and expired is None and "confetti" not in ps.text:
            expired = i
    assert fired is not None and expired is not None
    assert abs((expired - fired) / 60 - 0.5) < 0.1


def test_slerp_preserves_norm_where_lerp_does_not():
    a, b = torch.randn(1, 77, 384), torch.randn(1, 77, 384)
    n = a.norm(dim=-1).mean()
    assert abs(slerp(a, b, 0.5).norm(dim=-1).mean() - n) / n < 0.05
    assert (0.5 * a + 0.5 * b).norm(dim=-1).mean() < 0.8 * n
    assert torch.allclose(slerp(a, b, 0.0), a)
    assert torch.allclose(slerp(a, b, 1.0), b)
