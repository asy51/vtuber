"""Microphone driver: visemes from spectrum, mood from prosody.

Lip-sync is the one place in this system where latency is perceptually
unforgiving -- more than about 50 ms of audio-to-mouth lag reads as badly
dubbed -- so this path has no neural network in it at all. It is a cheap
spectral analysis on a short hop, which keeps the whole mic->mouth chain
inside a couple of frames.

Viseme selection uses the standard observation that vowel identity lives
mostly in the first two formants: F1 tracks mouth openness and F2 tracks
tongue position / lip rounding. We don't do true formant estimation (LPC roots
are overkill here); band-energy ratios are a good enough proxy at this
resolution, and `VisemeEstimator` is a swappable object if you later train a
small classifier on real data.

Prosody -> emotion is intentionally weak-weighted: pitch and energy genuinely
correlate with arousal, but barely at all with valence, so the mic can say
"excited" and should not be trusted to say "happy" rather than "angry". Chat
and hotkeys carry valence.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ...config import ControlSpec
from ..bus import DriverUpdate


@dataclass
class VisemeEstimator:
    sample_rate: int = 16_000
    #: Band edges in Hz, chosen around typical F1/F2 ranges for speech.
    f1_band: tuple[float, float] = (250.0, 900.0)
    f2_band: tuple[float, float] = (900.0, 2600.0)
    hf_band: tuple[float, float] = (3500.0, 7500.0)
    silence_db: float = -45.0

    def __post_init__(self) -> None:
        self._window: np.ndarray | None = None

    def _spectrum(self, block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(block)
        if self._window is None or len(self._window) != n:
            self._window = np.hanning(n).astype(np.float32)
        spec = np.abs(np.fft.rfft(block * self._window))
        freqs = np.fft.rfftfreq(n, 1.0 / self.sample_rate)
        return freqs, spec

    @staticmethod
    def _band(freqs: np.ndarray, spec: np.ndarray, lo: float, hi: float) -> float:
        m = (freqs >= lo) & (freqs < hi)
        return float(spec[m].sum()) if m.any() else 0.0

    def __call__(self, block: np.ndarray, axes: tuple[str, ...]) -> tuple[np.ndarray, float]:
        """block (mono float32, [-1,1]) -> (viseme simplex, openness 0..1)."""
        out = np.zeros(len(axes), dtype=np.float32)
        idx = {a: i for i, a in enumerate(axes)}

        rms = float(np.sqrt(np.mean(block.astype(np.float32) ** 2)) + 1e-9)
        db = 20.0 * np.log10(rms)
        if db < self.silence_db:
            out[idx["sil"]] = 1.0
            return out, 0.0

        freqs, spec = self._spectrum(block)
        f1 = self._band(freqs, spec, *self.f1_band)
        f2 = self._band(freqs, spec, *self.f2_band)
        hf = self._band(freqs, spec, *self.hf_band)
        total = f1 + f2 + hf + 1e-9

        # Openness from level, mapped from the dB range speech actually spans.
        openness = float(np.clip((db - self.silence_db) / 35.0, 0.0, 1.0))

        hf_ratio = hf / total
        f2_ratio = f2 / (f1 + f2 + 1e-9)

        if hf_ratio > 0.45:
            # Broadband high-frequency energy with little low content: fricative.
            out[idx["FV"]] = 1.0
        elif f2_ratio > 0.62:
            # Front vowels: high F2.
            out[idx["E"]] = f2_ratio
            out[idx["AI"]] = 1.0 - f2_ratio
        elif f2_ratio < 0.34:
            # Back / rounded vowels: low F2.
            out[idx["U"]] = 1.0 - f2_ratio
            out[idx["O"]] = f2_ratio
        else:
            out[idx["AI"]] = 1.0 - abs(f2_ratio - 0.48)
            out[idx["O"]] = abs(f2_ratio - 0.48)

        # Scale the whole mouth by openness and give the remainder to closure,
        # so quiet speech produces a nearly shut mouth rather than a weak vowel.
        out *= openness
        residual = 1.0 - float(out.sum())
        if residual > 0.0:
            out[idx["MBP"]] += residual * 0.35
            out[idx["sil"]] += residual * 0.65
        return out, openness


@dataclass
class MicDriver:
    """Consumes audio blocks and bids on visemes (+ weakly on emotion).

    `push_audio()` is the ingest point, so this works with sounddevice, a
    WebAudio websocket, or a wav file in a test, with no code change.
    """

    spec: ControlSpec = field(default_factory=ControlSpec)
    sample_rate: int = 16_000
    name: str = "mic"
    enabled: bool = True
    viseme_weight: float = 3.0
    emotion_weight: float = 0.35
    estimator: VisemeEstimator | None = None

    def __post_init__(self) -> None:
        self.estimator = self.estimator or VisemeEstimator(self.sample_rate)
        self._pending: np.ndarray | None = None
        self._pitch_hist: list[float] = []
        self._energy_hist: list[float] = []
        self.openness = 0.0

    def push_audio(self, block: np.ndarray) -> None:
        """Feed a mono float32 block. Last block before a poll wins."""
        self._pending = np.asarray(block, dtype=np.float32).reshape(-1)

    # -- prosody ------------------------------------------------------------

    def _pitch_hz(self, block: np.ndarray) -> float:
        """Autocorrelation pitch, restricted to the human speech range."""
        b = block - block.mean()
        if np.allclose(b, 0.0):
            return 0.0
        ac = np.correlate(b, b, mode="full")[len(b) - 1:]
        lo = int(self.sample_rate / 400.0)   # 400 Hz ceiling
        hi = int(self.sample_rate / 70.0)    # 70 Hz floor
        hi = min(hi, len(ac) - 1)
        if hi <= lo:
            return 0.0
        seg = ac[lo:hi]
        peak = int(np.argmax(seg)) + lo
        # Require the peak to be a real periodicity, not just noise.
        if ac[peak] < 0.25 * ac[0]:
            return 0.0
        return float(self.sample_rate / peak)

    def _arousal(self, block: np.ndarray) -> float:
        """0..1 arousal from pitch and energy, normalised to this speaker.

        Both are z-scored against a rolling history, because absolute pitch
        says more about who is talking than about how they feel.
        """
        pitch = self._pitch_hz(block)
        energy = float(np.sqrt(np.mean(block ** 2)) + 1e-9)
        if pitch > 0.0:
            self._pitch_hist.append(pitch)
            self._pitch_hist = self._pitch_hist[-200:]
        self._energy_hist.append(energy)
        self._energy_hist = self._energy_hist[-200:]

        def z(x: float, hist: list[float]) -> float:
            if len(hist) < 20:
                return 0.0
            mu, sd = float(np.mean(hist)), float(np.std(hist))
            return 0.0 if sd < 1e-6 else float(np.clip((x - mu) / (2.0 * sd), -1.0, 1.0))

        zp = z(pitch, self._pitch_hist) if pitch > 0.0 else 0.0
        ze = z(energy, self._energy_hist)
        return float(np.clip(0.5 * (0.6 * zp + 0.4 * ze) + 0.5, 0.0, 1.0))

    def poll(self, dt: float) -> DriverUpdate | None:
        if self._pending is None or len(self._pending) < 128:
            return None
        block, self._pending = self._pending, None

        visemes, self.openness = self.estimator(block, self.spec.viseme)
        upd = DriverUpdate().bid("viseme", visemes, self.viseme_weight)

        # Arousal only: nudge between sleepy, neutral and surprise. Valence is
        # not recoverable from prosody, so we refuse to guess at it.
        arousal = self._arousal(block)
        emo = np.zeros(len(self.spec.emotion), dtype=np.float32)
        i = {a: k for k, a in enumerate(self.spec.emotion)}
        if arousal < 0.35:
            emo[i["sleepy"]] = (0.35 - arousal) / 0.35
            emo[i["neutral"]] = 1.0 - emo[i["sleepy"]]
        elif arousal > 0.65:
            emo[i["surprise"]] = (arousal - 0.65) / 0.35
            emo[i["neutral"]] = 1.0 - emo[i["surprise"]]
        else:
            emo[i["neutral"]] = 1.0
        upd.bid("emotion", emo, self.emotion_weight)
        return upd

    # -- optional live capture ---------------------------------------------

    def open_stream(self, block_ms: int = 20):
        """Start a sounddevice input stream feeding `push_audio`."""
        import sounddevice as sd  # optional dependency

        frames = int(self.sample_rate * block_ms / 1000)

        def cb(indata, _frames, _time, status):
            self.push_audio(indata[:, 0])

        stream = sd.InputStream(samplerate=self.sample_rate, channels=1,
                                blocksize=frames, dtype="float32", callback=cb)
        stream.start()
        return stream
