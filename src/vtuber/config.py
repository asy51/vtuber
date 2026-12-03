"""Model and runtime configuration, plus the compute budget everything is sized against.

The whole project is organised around one number: 16.67 ms, the frame period at
60 fps. Every component below carries a FLOP budget derived from an estimate of
sustained phone-GPU throughput, and `vtuber.bench` checks the real models
against these numbers so the budget cannot silently rot.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Literal


# --------------------------------------------------------------------------
# Compute budget
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class DeviceProfile:
    """Sustained (not peak) fp16 throughput we assume for a target device.

    Peak vendor TFLOPS numbers are useless for sizing: a diffusion UNet is
    memory- and launch-bound in places, and WebGPU adds dispatch overhead on
    top. These values are deliberately conservative achieved-throughput
    estimates, and `bench` reports a measured scaling factor against the
    development GPU so they can be recalibrated with evidence.
    """

    name: str
    tflops_sustained: float
    notes: str = ""


DEVICE_PROFILES: dict[str, DeviceProfile] = {
    # ~50-60% of peak fp16 is a realistic WebGPU ceiling on mobile.
    "phone-flagship": DeviceProfile(
        "phone-flagship", 1.2, "A17/8 Gen 3 class GPU via WebGPU"
    ),
    "phone-midrange": DeviceProfile(
        "phone-midrange", 0.45, "Adreno 6xx / Mali-G68 class via WebGPU"
    ),
    "desktop-webgpu": DeviceProfile(
        "desktop-webgpu", 12.0, "RTX 3080 via WebGPU (dispatch-bound, not compute-bound)"
    ),
    "desktop-cuda": DeviceProfile(
        "desktop-cuda", 35.0, "RTX 3080 fp16 via CUDA, achieved"
    ),
}


@dataclass(frozen=True)
class FrameBudget:
    """Per-frame time budget, split across the two kinds of runtime tick.

    The 60 fps output is *not* 60 diffusion steps. Keyframe ticks run the
    student UNet and the decoder; warp ticks only run the flow net and a
    bilinear resample of the last decoded RGB frame. The hard constraint is
    that a *keyframe* tick still fits inside one frame period, because a
    keyframe lands on an ordinary frame boundary and cannot be allowed to
    stall the swap chain.
    """

    target_fps: int = 60
    keyframe_hz: float = 12.0

    # Per-component ceilings, in GFLOPs per invocation.
    unet_gflops: float = 8.0
    decoder_gflops: float = 3.0
    flow_gflops: float = 1.0
    # Off the hot path: only runs when the prompt text actually changes.
    text_encoder_gflops: float = 2.0

    @property
    def frame_period_ms(self) -> float:
        return 1000.0 / self.target_fps

    @property
    def warp_ticks_per_keyframe(self) -> float:
        return self.target_fps / self.keyframe_hz - 1.0

    def keyframe_ms(self, dev: DeviceProfile) -> float:
        g = self.unet_gflops + self.decoder_gflops
        return g / dev.tflops_sustained  # GFLOP / TFLOPs == ms

    def warp_ms(self, dev: DeviceProfile) -> float:
        return self.flow_gflops / dev.tflops_sustained

    def mean_frame_ms(self, dev: DeviceProfile) -> float:
        n = self.warp_ticks_per_keyframe
        return (self.keyframe_ms(dev) + n * self.warp_ms(dev)) / (n + 1.0)

    def duty_cycle(self, dev: DeviceProfile) -> float:
        """Fraction of wall-clock the GPU spends on the avatar."""
        return self.mean_frame_ms(dev) / self.frame_period_ms


# --------------------------------------------------------------------------
# Conditioning
# --------------------------------------------------------------------------

#: Emotion basis. The student learns one embedding per axis and the runtime
#: blends them, so expression is a continuous vector rather than a label.
EMOTION_AXES: tuple[str, ...] = (
    "neutral", "joy", "sad", "anger", "surprise",
    "fear", "disgust", "smug", "shy", "sleepy",
)

#: Viseme basis (Preston-Blair style, the usual VTuber mouth set).
VISEME_AXES: tuple[str, ...] = (
    "sil", "AI", "E", "O", "U", "MBP", "FV", "L", "WQ", "etc",
)

#: Head/body pose channels driven by webcam or idle motion.
POSE_AXES: tuple[str, ...] = (
    "yaw", "pitch", "roll", "lean_x", "lean_y",
    "blink_l", "blink_r", "brow_l", "brow_r", "breath",
)


@dataclass(frozen=True)
class ControlSpec:
    emotion: tuple[str, ...] = EMOTION_AXES
    viseme: tuple[str, ...] = VISEME_AXES
    pose: tuple[str, ...] = POSE_AXES

    @property
    def dim(self) -> int:
        return len(self.emotion) + len(self.viseme) + len(self.pose)

    def slice_of(self, group: Literal["emotion", "viseme", "pose"]) -> slice:
        e, v, p = len(self.emotion), len(self.viseme), len(self.pose)
        return {
            "emotion": slice(0, e),
            "viseme": slice(e, e + v),
            "pose": slice(e + v, e + v + p),
        }[group]


# --------------------------------------------------------------------------
# Model configs
# --------------------------------------------------------------------------

@dataclass
class UNetConfig:
    latent_ch: int = 4
    latent_size: int = 32          # 32 * f8 => 256px output
    channels: tuple[int, ...] = (88, 176, 264)
    blocks_per_level: int = 2
    attn_levels: tuple[int, ...] = (1, 2)   # cross-attn here
    self_attn_levels: tuple[int, ...] = (2,)
    head_dim: int = 48
    ctx_dim: int = 384             # distilled text-encoder width
    mod_dim: int = 256             # timestep + control modulation width
    control_dim: int = field(default_factory=lambda: ControlSpec().dim)


@dataclass
class DecoderConfig:
    """TAESD-class decoder: thin, taper channels as resolution climbs."""
    latent_ch: int = 4
    # one entry per resolution stage, 32 -> 64 -> 128 -> 256
    channels: tuple[int, ...] = (80, 48, 20, 8)
    # Per-stage block counts. Capacity is cheap at 32x32 and brutally
    # expensive at 256x256, so depth is front-loaded.
    blocks_per_stage: tuple[int, ...] = (3, 3, 2, 1)
    out_ch: int = 3


@dataclass
class FlowConfig:
    """In-between frame generator: latent-res flow + blend mask + RGB polish."""
    latent_ch: int = 4
    latent_size: int = 32
    channels: int = 48
    n_blocks: int = 4
    refine_ch: int = 16
    refine_size: int = 64          # RGB residual predicted here, upsampled
    control_dim: int = field(default_factory=lambda: ControlSpec().dim)


@dataclass
class TextEncoderConfig:
    """Distilled CLIP-ish text tower. Off the per-frame path by design."""
    vocab_size: int = 49408
    max_len: int = 77
    width: int = 384
    layers: int = 4
    heads: int = 6


@dataclass
class AvatarConfig:
    unet: UNetConfig = field(default_factory=UNetConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    text: TextEncoderConfig = field(default_factory=TextEncoderConfig)
    control: ControlSpec = field(default_factory=ControlSpec)
    budget: FrameBudget = field(default_factory=FrameBudget)

    @property
    def image_size(self) -> int:
        return self.unet.latent_size * 8

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS: dict[str, AvatarConfig] = {}


def _register_presets() -> None:
    PRESETS["balanced"] = AvatarConfig()

    # Midrange phones: 192px output, narrower everything.
    midrange = AvatarConfig(
        unet=UNetConfig(latent_size=24, channels=(64, 128, 192), ctx_dim=256),
        decoder=DecoderConfig(channels=(56, 40, 16, 8)),
        flow=FlowConfig(latent_size=24, channels=32, n_blocks=3),
        text=TextEncoderConfig(width=256, layers=3, heads=4),
        budget=FrameBudget(keyframe_hz=10.0, unet_gflops=3.0, decoder_gflops=1.5),
    )
    PRESETS["midrange"] = midrange

    # Desktop / quality reference, still single-step.
    quality = AvatarConfig(
        unet=UNetConfig(latent_size=48, channels=(128, 256, 384), blocks_per_level=2),
        decoder=DecoderConfig(channels=(112, 80, 40, 16)),
        flow=FlowConfig(latent_size=48, channels=64),
        # Desktop reference, not a phone target: these ceilings are set from
        # what the preset actually costs, so `bench` stays honest about it
        # fitting a desktop frame and blowing a mobile one.
        budget=FrameBudget(keyframe_hz=15.0, unet_gflops=40.0, decoder_gflops=20.0,
                           flow_gflops=4.0),
    )
    PRESETS["quality"] = quality


_register_presets()


def get_config(name: str = "balanced") -> AvatarConfig:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; have {sorted(PRESETS)}")
    return PRESETS[name]
