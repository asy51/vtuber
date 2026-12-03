"""`vtuber-bench` -- the one command that tells you whether this thing holds 60 fps.

Reports three layers, because they disagree and the disagreement is the point:

  1. **FLOPs vs budget** -- what the architecture costs on paper.
  2. **Measured latency** -- eager vs CUDA-graph, which on small models differ
     by ~5x. Paper FLOPs predict the graphed number badly and the eager number
     not at all.
  3. **End-to-end engine** -- the real tick loop, with keyframe scheduling,
     control smoothing and the quality governor running.

Then it projects to the phone profiles, flagging any preset whose keyframe
tick does not fit inside one frame period.
"""

from __future__ import annotations

import argparse
import json

import torch

from ..config import DEVICE_PROFILES, get_config
from ..models.flow_warp import FlowWarpNet
from ..models.text_encoder import TinyTextEncoder
from ..models.tiny_decoder import TinyDecoder
from ..models.tiny_unet import TinyUNet
from ..runtime.engine import AvatarEngine
from ..runtime.pipeline import KeyframePipeline, WarpPipeline
from .flops import profile_all
from .latency import benchmark_component


def _hr(title: str) -> None:
    print(f"\n\033[1m{title}\033[0m\n" + "-" * 72)


def run(preset: str, *, device: str = "cuda", frames: int = 600,
        components: bool = True, json_out: bool = False) -> dict:
    cfg = get_config(preset)
    b = cfg.budget
    result: dict = {"preset": preset, "image_size": cfg.image_size,
                    "keyframe_hz": b.keyframe_hz, "target_fps": b.target_fps}

    _hr(f"1. FLOP budget — {preset} @ {cfg.image_size}px")
    costs = profile_all(preset)
    result["flops"] = []
    for c in costs:
        flag = "ok  " if c.within_budget else "OVER"
        print(f"  {flag} {c.name:26s} {c.gflops:7.3f} / {c.budget_gflops:<5.1f} GF   "
              f"{c.params / 1e6:6.2f}M params")
        result["flops"].append({"name": c.name, "gflops": c.gflops,
                                "budget": c.budget_gflops, "params": c.params})
    kf_gf = sum(c.gflops for c in costs if "keyframe" in c.name)
    warp_gf = sum(c.gflops for c in costs if "warp" in c.name)
    total_params = sum(c.params for c in costs)
    print(f"       keyframe tick {kf_gf:6.2f} GF | warp tick {warp_gf:5.2f} GF "
          f"| {total_params / 1e6:.1f}M params total")

    cuda = device == "cuda" and torch.cuda.is_available()

    if components and cuda:
        _hr("2. Measured latency (fp16, batch 1)")
        unet, dec = TinyUNet(cfg.unet), TinyDecoder(cfg.decoder)
        flow, text = FlowWarpNet(cfg.flow), TinyTextEncoder(cfg.text)
        kf_pipe = KeyframePipeline(unet, dec)
        wp_pipe = WarpPipeline(flow)
        result["latency"] = []
        jobs = [
            (kf_pipe, kf_pipe.example_inputs(), "keyframe"),
            (wp_pipe, wp_pipe.example_inputs(image_size=cfg.image_size), "warp"),
            (text, text.example_inputs(), "text"),
        ]
        for mod, inp, name in jobs:
            for r in benchmark_component(mod, inp, name,
                                         try_graph=(name != "text")):
                print(f"  {r}")
                result["latency"].append({"name": r.name, "p50_ms": r.p50_ms,
                                          "p99_ms": r.p99_ms, "min_ms": r.min_ms})

    if cuda:
        _hr(f"3. End-to-end engine ({frames} frames)")
        for graphs in (False, True):
            eng = AvatarEngine(cfg, device=device, dtype=torch.float16, cuda_graphs=graphs)
            eng.run(60)                       # warm up, then reset counters
            eng.stats = type(eng.stats)()
            eng.run(frames)
            s = eng.stats.summary(b.frame_period_ms)
            tag = "cudagraph" if eng.graphed else "eager"
            print(f"  {tag:10s} keyframe p50 {s['keyframe_ms_p50']:6.2f} "
                  f"p99 {s['keyframe_ms_p99']:6.2f} | warp p50 {s['warp_ms_p50']:5.2f} "
                  f"| overruns {s['overrun_pct']:5.2f}% | governor {s['governor_events']}")
            result[f"engine_{tag}"] = s

    _hr("4. Phone projection (from measured FLOPs)")
    period = b.frame_period_ms
    result["projection"] = {}
    for name, dev in DEVICE_PROFILES.items():
        kf_ms = kf_gf / dev.tflops_sustained
        wp_ms = warp_gf / dev.tflops_sustained
        n = b.warp_ticks_per_keyframe
        mean = (kf_ms + n * wp_ms) / (n + 1)
        verdict = "fits" if kf_ms <= period else "BLOWS FRAME"
        print(f"  {name:16s} keyframe {kf_ms:7.2f} ms [{verdict:11s}] "
              f"warp {wp_ms:5.2f} ms  mean {mean:5.2f} ms  duty {mean / period * 100:5.1f}%")
        result["projection"][name] = {"keyframe_ms": kf_ms, "warp_ms": wp_ms,
                                      "mean_ms": mean, "fits": kf_ms <= period}
    print(f"\n  frame period at {b.target_fps} fps = {period:.2f} ms")
    print("  NOTE: projections scale measured FLOPs by an assumed sustained-throughput\n"
          "  figure per device (see config.DEVICE_PROFILES). Measured desktop latency\n"
          "  above is 10x worse than its own FLOP projection because these models are\n"
          "  launch-bound, not compute-bound -- treat phone numbers as a ceiling, not\n"
          "  a prediction, until measured on hardware.")

    if json_out:
        print(json.dumps(result, indent=2))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark the avatar pipeline")
    ap.add_argument("--preset", default="balanced",
                    help="balanced | midrange | quality")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--no-components", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--all-presets", action="store_true")
    a = ap.parse_args()
    presets = ["balanced", "midrange", "quality"] if a.all_presets else [a.preset]
    for p in presets:
        run(p, device=a.device, frames=a.frames,
            components=not a.no_components, json_out=a.json)


if __name__ == "__main__":
    main()
