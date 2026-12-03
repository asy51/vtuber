"""ONNX export for the WebGPU target.

Three graphs ship to the browser, matching how the runtime actually calls
them:

  `keyframe.onnx`  -- UNet + decoder, run ~12x/second
  `warp.onnx`      -- flow net + resample, run on every other frame
  `text.onnx`      -- the text tower, run only when the prompt changes

Splitting this way rather than exporting one monolith matters for the web
client: ONNX Runtime Web allocates GPU buffers per session, and the text
session can be created lazily and even evicted, since it is off the hot path.

Opset 18 is the floor here. `GridSample` (the resample in `apply_warp`) needs
16, and the WebGPU execution provider's coverage of it is meaningfully better
at 18.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from ..config import AvatarConfig, get_config
from ..models.flow_warp import FlowWarpNet
from ..models.text_encoder import TinyTextEncoder
from ..models.tiny_decoder import TinyDecoder
from ..models.tiny_unet import TinyUNet
from ..runtime.pipeline import KeyframePipeline, WarpPipeline

OPSET = 18


@dataclass
class ExportedGraph:
    name: str
    path: Path
    size_mb: float
    inputs: list[str]
    outputs: list[str]
    max_abs_err: float | None = None


def _export(module: torch.nn.Module, args: tuple, path: Path,
            input_names: list[str], output_names: list[str],
            name: str, fp16: bool = False) -> ExportedGraph:
    path.parent.mkdir(parents=True, exist_ok=True)
    module = module.eval()
    if fp16:
        module = module.half()
        args = tuple(
            a.half() if torch.is_tensor(a) and a.is_floating_point() else a
            for a in args
        )
    with torch.no_grad():
        torch.onnx.export(
            module, args, str(path),
            input_names=input_names, output_names=output_names,
            opset_version=OPSET, do_constant_folding=True,
            dynamo=False,
        )
    return ExportedGraph(
        name=name, path=path,
        size_mb=path.stat().st_size / 1e6,
        inputs=input_names, outputs=output_names,
    )


def export_keyframe(cfg: AvatarConfig, out: Path, *,
                    unet: TinyUNet | None = None,
                    decoder: TinyDecoder | None = None,
                    fp16: bool = False) -> ExportedGraph:
    pipe = KeyframePipeline(unet or TinyUNet(cfg.unet), decoder or TinyDecoder(cfg.decoder))
    name = "keyframe_fp16.onnx" if fp16 else "keyframe.onnx"
    return _export(
        pipe, pipe.example_inputs(), out / name,
        ["noise", "prev_latent", "t", "control", "ctx"],
        ["latent", "rgb"], "keyframe", fp16=fp16,
    )


def export_warp(cfg: AvatarConfig, out: Path, *,
                flow: FlowWarpNet | None = None,
                fp16: bool = False) -> ExportedGraph:
    pipe = WarpPipeline(flow or FlowWarpNet(cfg.flow))
    name = "warp_fp16.onnx" if fp16 else "warp.onnx"
    return _export(
        pipe, pipe.example_inputs(image_size=cfg.image_size), out / name,
        ["prev_latent", "prev_rgb", "control_prev", "control_now", "phase"],
        ["rgb"], "warp", fp16=fp16,
    )


def export_text(cfg: AvatarConfig, out: Path, *,
                text: TinyTextEncoder | None = None,
                fp16: bool = False) -> ExportedGraph:
    enc = text or TinyTextEncoder(cfg.text)
    name = "text_fp16.onnx" if fp16 else "text.onnx"
    return _export(enc, enc.example_inputs(), out / name,
                   ["tokens"], ["ctx"], "text", fp16=fp16)


def verify(graph: ExportedGraph, module: torch.nn.Module, args: tuple,
           rtol: float = 2e-2) -> float:
    """Run the exported graph and compare against eager torch.

    Reports the max absolute error rather than asserting a tolerance: the
    numbers that matter differ per graph (the warp graph's `GridSample` is
    exact, the keyframe graph accumulates conv differences), and a caller
    deciding what is acceptable is better than a hidden threshold.
    """
    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(str(graph.path), providers=["CPUExecutionProvider"])
    feed = {n: a.detach().cpu().numpy() for n, a in zip(graph.inputs, args)}
    got = sess.run(None, feed)
    with torch.no_grad():
        ref = module.eval()(*args)
    ref = (ref,) if torch.is_tensor(ref) else ref
    err = max(float(np.abs(g - r.detach().cpu().numpy()).max()) for g, r in zip(got, ref))
    graph.max_abs_err = err
    return err


def quantize_int8(path: Path, out_path: Path | None = None) -> Path:
    """Dynamic int8 quantisation of weights.

    Roughly halves download size again over fp16. Conv kernels are excluded:
    at these channel widths int8 convs are not reliably faster on the WebGPU
    provider, and they visibly cost quality in the decoder, where an 8-bit
    output head shows as banding on skin gradients. The win here is transfer
    size on the big MatMul/Gemm weights -- mostly the text tower's embedding.
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_path = out_path or path.with_name(path.stem + "_int8.onnx")
    quantize_dynamic(
        str(path), str(out_path),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
        extra_options={"MatMulConstBOnly": True},
    )
    return out_path


def write_web_vocab(out: Path, pruned, tokenizer=None) -> dict:
    """Emit the word->id table the browser tokeniser needs.

    Word-level, not BPE: the shipped embedding was pruned to exactly this
    corpus, so these are the words the avatar was distilled on. See the
    `tokenize` docstring in web/app.js for why that is acceptable for the demo
    and what to replace it with before exposing free text to users.
    """
    from .prune import default_prompt_corpus

    words: dict[str, int] = {}
    corpus = default_prompt_corpus()
    seen = set()
    for prompt in corpus:
        for w in prompt.lower().replace(",", " ").replace("(", " ").replace(")", " ").split():
            w = "".join(ch for ch in w if ch.isalnum())
            if w:
                seen.add(w)
    for w in sorted(seen):
        if tokenizer is not None:
            ids = tokenizer(w, padding=False, truncation=True)["input_ids"]
            core = [i for i in ids][1:-1]
            raw = core[0] if core else None
        else:
            raw = abs(hash(w)) % 49408
        if raw is None:
            continue
        mapped = pruned.id_map.get(raw) if pruned is not None else raw
        words[w] = mapped if mapped is not None else (
            pruned.unk_slot if pruned is not None else 0)

    table = {
        "words": words,
        "unk": pruned.unk_slot if pruned is not None else 0,
        "bos": 0,
        "eos": pruned.unk_slot if pruned is not None else 0,
        "note": "word-level table over the pruned vocabulary; not CLIP BPE",
    }
    (out / "vocab.json").write_text(json.dumps(table, indent=0))
    return table


def export_all(preset: str = "balanced", out: str | Path = "web/models",
               verify_graphs: bool = True, int8: bool = False,
               fp16: bool = True, prune_vocab: bool = True) -> list[ExportedGraph]:
    cfg = get_config(preset)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    graphs: list[ExportedGraph] = []

    unet, dec, flow = TinyUNet(cfg.unet), TinyDecoder(cfg.decoder), FlowWarpNet(cfg.flow)
    text = TinyTextEncoder(cfg.text)

    pruned_vocab = None
    if prune_vocab:
        from .prune import default_prompt_corpus, prune_text_encoder
        words = set()
        for p in default_prompt_corpus():
            for w in p.lower().replace(",", " ").replace("(", " ").replace(")", " ").split():
                w = "".join(ch for ch in w if ch.isalnum())
                if w:
                    words.add(w)
        keep = {abs(hash(w)) % cfg.text.vocab_size for w in words} | set(range(512))
        text, pruned_vocab = prune_text_encoder(text, keep)

    # Verification compares an fp32 export against eager fp32 torch. Doing it
    # on the fp16 graph instead would measure fp16 rounding, not export
    # fidelity, and drown the signal we actually want.
    errs: dict[str, float] = {}
    if verify_graphs:
        probe_dir = out if not fp16 else out / "_verify"
        kf32 = export_keyframe(cfg, probe_dir, unet=unet, decoder=dec, fp16=False)
        wp32 = export_warp(cfg, probe_dir, flow=flow, fp16=False)
        tx32 = export_text(cfg, probe_dir, text=text, fp16=False)
        kf_pipe = KeyframePipeline(unet, dec)
        wp_pipe = WarpPipeline(flow)
        errs["keyframe"] = verify(kf32, kf_pipe, kf_pipe.example_inputs())
        errs["warp"] = verify(wp32, wp_pipe,
                              wp_pipe.example_inputs(image_size=cfg.image_size))
        errs["text"] = verify(tx32, text, text.example_inputs())
        if fp16:
            # Scratch copies; the fp16 graphs below are what ship.
            for g in (kf32, wp32, tx32):
                g.path.unlink(missing_ok=True)
            probe_dir.rmdir()
        else:
            graphs += [kf32, wp32, tx32]

    if not (verify_graphs and not fp16):
        # fp32 + verify already produced exactly these files.
        kf = export_keyframe(cfg, out, unet=unet, decoder=dec, fp16=fp16)
        wp = export_warp(cfg, out, flow=flow, fp16=fp16)
        tx = export_text(cfg, out, text=text, fp16=fp16)
        for g in (kf, wp, tx):
            g.max_abs_err = errs.get(g.name)
        graphs += [kf, wp, tx]

    write_web_vocab(out, pruned_vocab, getattr(None, "tokenizer", None))

    if int8:
        for g in list(graphs):
            q = quantize_int8(g.path)
            graphs.append(ExportedGraph(
                f"{g.name}_int8", q, q.stat().st_size / 1e6, g.inputs, g.outputs))

    manifest = {
        "preset": preset,
        "dtype": "float16" if fp16 else "float32",
        "vocab_size": text.cfg.vocab_size,
        "image_size": cfg.image_size,
        "latent_size": cfg.unet.latent_size,
        "latent_ch": cfg.unet.latent_ch,
        "ctx_dim": cfg.unet.ctx_dim,
        "max_len": cfg.text.max_len,
        "control_dim": cfg.control.dim,
        "control_axes": {
            "emotion": list(cfg.control.emotion),
            "viseme": list(cfg.control.viseme),
            "pose": list(cfg.control.pose),
        },
        "keyframe_hz": cfg.budget.keyframe_hz,
        "target_fps": cfg.budget.target_fps,
        "opset": OPSET,
        "graphs": [
            {"name": g.name, "file": g.path.name, "size_mb": round(g.size_mb, 2),
             "inputs": g.inputs, "outputs": g.outputs,
             "max_abs_err": g.max_abs_err}
            for g in graphs
        ],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return graphs


def main() -> None:
    ap = argparse.ArgumentParser(description="Export the avatar graphs to ONNX")
    ap.add_argument("--preset", default="balanced")
    ap.add_argument("--out", default="web/models")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--fp32", action="store_true", help="ship fp32 instead of fp16")
    ap.add_argument("--full-vocab", action="store_true",
                    help="skip vocabulary pruning (much larger text graph)")
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args()
    for g in export_all(a.preset, a.out, verify_graphs=not a.no_verify, int8=a.int8,
                        fp16=not a.fp32, prune_vocab=not a.full_vocab):
        err = "" if g.max_abs_err is None else f"  max|err| {g.max_abs_err:.2e}"
        print(f"{g.name:16s} {g.size_mb:7.2f} MB  -> {g.path}{err}")


if __name__ == "__main__":
    main()
