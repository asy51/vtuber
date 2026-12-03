"""`vtuber-distill` -- run the distillation stages.

Stages are ordered by dependency (decoder and text are independent; the UNet
wants the distilled text tower; the flow net needs a trained keyframe model),
and `--stages` accepts any subset so you can resume.

Checkpoints are per-stage rather than one blob, because that is how the
components are actually swapped: retraining the decoder for a new art style
should not invalidate the UNet.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from ..config import get_config
from ..models.flow_warp import FlowWarpNet
from ..models.text_encoder import TinyTextEncoder
from ..models.tiny_decoder import TinyDecoder
from ..models.tiny_unet import TinyUNet
from .stages import (DecoderStage, FlowStage, FlowStageConfig, StageConfig,
                     TextStage, UNetStage, UNetStageConfig)
from .teacher import DiffusersTeacher, SyntheticTeacher

STAGE_ORDER = ["decoder", "text", "unet", "flow"]


def _load_if(path: Path, module: torch.nn.Module, name: str) -> bool:
    ckpt = path / f"{name}.pt"
    if ckpt.exists():
        module.load_state_dict(torch.load(ckpt, map_location="cpu"))
        print(f"  loaded {ckpt}")
        return True
    return False


def _save(path: Path, module: torch.nn.Module, name: str) -> None:
    path.mkdir(parents=True, exist_ok=True)
    torch.save(module.state_dict(), path / f"{name}.pt")
    print(f"  saved {path / f'{name}.pt'}")


def _report(name: str, history: list[dict], keys: tuple[str, ...]) -> dict:
    out = {"stage": name, "steps": len(history)}
    print(f"  {name}: {len(history)} steps")
    for k in keys:
        vals = [h[k] for h in history if k in h]
        if len(vals) < 4:
            continue
        head = statistics.fmean(vals[:max(1, len(vals) // 10)])
        tail = statistics.fmean(vals[-max(1, len(vals) // 10):])
        arrow = "v" if tail < head else "^"
        print(f"    {k:14s} {head:10.4f} -> {tail:10.4f}  [{arrow}]")
        out[k] = {"first": head, "last": tail}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Distil the avatar models")
    ap.add_argument("--preset", default="balanced")
    ap.add_argument("--stages", default="all",
                    help="comma-separated subset of: " + ",".join(STAGE_ORDER))
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--teacher", default="synthetic",
                    help="'synthetic', or a diffusers model id e.g. stabilityai/sd-turbo")
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=None,
                    help="UNet regression-only warmup steps (default: steps//4)")
    a = ap.parse_args()

    cfg = get_config(a.preset)
    out = Path(a.out) / a.preset
    stages = STAGE_ORDER if a.stages == "all" else [s.strip() for s in a.stages.split(",")]
    for s in stages:
        if s not in STAGE_ORDER:
            raise SystemExit(f"unknown stage {s!r}; choose from {STAGE_ORDER}")

    if a.teacher == "synthetic":
        teacher = SyntheticTeacher(cfg=cfg, device=a.device, dtype=torch.float32)
        print("TEACHER: synthetic harness (random weights).\n"
              "  Losses will descend on the deterministic prompt->latent map, which\n"
              "  validates wiring and stability, but the result is NOT a usable\n"
              "  avatar. Pass --teacher stabilityai/sd-turbo to distil for real.")
    else:
        teacher = DiffusersTeacher(a.teacher, device=a.device, guidance=a.guidance)
        print(f"TEACHER: {a.teacher} (guidance {a.guidance})")

    sc = StageConfig(batch_size=a.batch_size, device=a.device, dtype=torch.float32,
                     **({"lr": a.lr} if a.lr else {}))

    unet, dec = TinyUNet(cfg.unet), TinyDecoder(cfg.decoder)
    text, flow = TinyTextEncoder(cfg.text), FlowWarpNet(cfg.flow)
    for m, n in ((unet, "unet"), (dec, "decoder"), (text, "text"), (flow, "flow")):
        _load_if(out, m, n)

    summary = []
    t_start = time.monotonic()

    if "decoder" in stages:
        print("\n== stage: decoder ==")
        st = DecoderStage(teacher, cfg, sc, student=dec)
        summary.append(_report("decoder", st.fit(a.steps), ("loss", "l1", "grad")))
        _save(out, dec, "decoder")

    if "text" in stages:
        print("\n== stage: text ==")
        st = TextStage(teacher, cfg, sc, student=text)
        summary.append(_report("text", st.fit(a.steps), ("loss", "cos")))
        _save(out, text, "text")

    if "unet" in stages:
        print("\n== stage: unet (one-step, DMD + adversarial) ==")
        usc = UNetStageConfig(
            batch_size=a.batch_size, device=a.device, dtype=torch.float32,
            warmup_steps=a.warmup if a.warmup is not None else max(1, a.steps // 4),
            **({"lr": a.lr} if a.lr else {}),
        )
        st = UNetStage(teacher, cfg, usc, student=unet, text_student=text)
        summary.append(_report("unet", st.fit(a.steps),
                               ("regress", "dmd", "adv_g", "adv_d", "critic")))
        _save(out, unet, "unet")

    if "flow" in stages:
        print("\n== stage: flow ==")
        fsc = FlowStageConfig(batch_size=a.batch_size, device=a.device,
                              dtype=torch.float32, **({"lr": a.lr} if a.lr else {}))
        st = FlowStage(unet, dec, cfg, fsc, student=flow)
        summary.append(_report("flow", st.fit(a.steps),
                               ("loss", "photo", "smooth", "mask_mean", "flow_px")))
        _save(out, flow, "flow")

    meta = {
        "preset": a.preset, "steps": a.steps, "teacher": a.teacher,
        "synthetic_teacher": getattr(teacher, "is_synthetic", False),
        "stages": stages, "wall_clock_s": round(time.monotonic() - t_start, 1),
        "summary": summary,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_summary.json").write_text(json.dumps(meta, indent=2))
    print(f"\ndone in {meta['wall_clock_s']}s -> {out}")
    if meta["synthetic_teacher"]:
        print("REMINDER: synthetic teacher — these weights produce noise, not a face.")


if __name__ == "__main__":
    main()
