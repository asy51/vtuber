"""`vtuber-atlas` -- pre-render a character as layered sprites with a pretrained LDM.

Why sprites: neither a phone (Tensor G5, ~1.7 TFLOPS) nor an M2 can run a
diffusion UNet at 60 fps. They *can* composite a handful of images at 60 fps
with headroom to spare. So the expensive model runs once per character, and
the device only animates.

What gets rendered, per emotion:

    base.jpg                 expression, mouth closed, eyes open
    mouth_open.png           RGBA patch, alpha-masked to the mouth
    mouth_round.png          RGBA patch ("O"/"U" shapes)
    eyes_closed.png          RGBA patch for blinks

Patches rather than whole frames because a one-step model re-rolls hair and
shading whenever the prompt changes, even with fixed noise. Swapping whole
frames for every syllable would make the hair shimmer while talking. Pasting
just the mouth keeps everything else rock still.

Locating the face without a face detector: SD's cross-attention for the token
"eyes" peaks sharply on the two eyes (the token "mouth" does not -- it smears
over the lower face). So eyes come from attention, the mouth is placed by
facial proportion relative to them, and both masks are then tightened to where
the variant actually differs from the base.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..control.prompt import EMOTION_PROMPTS
from .renderer import EMOTION_AXES

STYLE = "anime style portrait, upper body, facing viewer, looking at viewer, clean cel shading, simple plain background"
VARIANTS = {
    "base": "closed mouth, eyes open",
    "mouth_open": "mouth wide open, talking, eyes open",
    "mouth_round": "small round o-shaped open mouth, eyes open",
    "eyes_closed": "closed mouth, eyes closed, eyelids shut, blinking",
}


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class _AttnCapture:
    """Cross-attention processor that records maps for chosen token indices."""

    def __init__(self):
        self.idx: list[int] | None = None
        self.maps: list[torch.Tensor] = []

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, **kw):
        q = attn.head_to_batch_dim(attn.to_q(hidden_states))
        k = attn.head_to_batch_dim(attn.to_k(encoder_hidden_states))
        v = attn.head_to_batch_dim(attn.to_v(encoder_hidden_states))
        p = attn.get_attention_scores(q, k, None)
        n = int(round(p.shape[1] ** 0.5))
        if self.idx is not None and n in (16, 32):
            self.maps.append(p[:, :, self.idx].float().mean(0).T.reshape(len(self.idx), n, n))
        h = attn.batch_to_head_dim(torch.bmm(p, v))
        return attn.to_out[1](attn.to_out[0](h))


def _blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of an (H, W) map."""
    r = max(1, int(3 * sigma))
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    y = x[None, None]
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return y[0, 0]


def _ellipse(h: int, w: int, cx: float, cy: float, rx: float, ry: float, device) -> torch.Tensor:
    yy, xx = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                            torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
    d = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    return (1 - d).clamp(0, 1).sqrt()          # soft-edged, 1 at centre


class AtlasBuilder:
    def __init__(self, model_id="stabilityai/sd-turbo", decoder_id="madebyollin/taesd",
                 size=512, device=None):
        from diffusers import AutoencoderTiny, EulerDiscreteScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        self.device = pick_device(device)
        self.dtype = torch.float32 if self.device.type == "cpu" else torch.float16
        kw = dict(torch_dtype=self.dtype, variant="fp16")
        self.size = size
        self.tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
        self.text = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", **kw)
        self.unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", **kw)
        self.vae = AutoencoderTiny.from_pretrained(decoder_id, torch_dtype=self.dtype)
        for m in (self.text, self.unet, self.vae):
            m.to(self.device).eval().requires_grad_(False)
        a = EulerDiscreteScheduler.from_pretrained(model_id, subfolder="scheduler").alphas_cumprod[999].item()
        self._sa, self._s1a = a ** 0.5, (1 - a) ** 0.5
        self.capture = _AttnCapture()
        self.unet.set_attn_processor({k: (self.capture if "attn2" in k else v)
                                      for k, v in self.unet.attn_processors.items()})

    def prompt(self, identity: str, emotion: str, variant: str) -> str:
        emo = EMOTION_PROMPTS[emotion]
        if variant == "eyes_closed":
            # Emotion phrases carry their own eye words ("wide eyes", "eyes
            # crinkled"); left in, they fight "eyes closed" and the model
            # compromises on blank white eyes with no iris.
            emo = ", ".join(p for p in emo.split(", ")
                            if not re.search(r"eye|gaze|lid", p)) or "expression"
            identity = re.sub(r"\b(with )?[a-z-]+ eyes\b,?", "", identity).strip(" ,")
        return f"{identity}, {emo}, {VARIANTS[variant]}, {STYLE}"

    @torch.no_grad()
    def render(self, prompt: str, noise: torch.Tensor, attend: list[str] = ()) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """-> (3, H, W) float in [0, 1], attention maps (H, W) for each word in `attend`."""
        ids = self.tokenizer(prompt, padding="max_length", max_length=77, truncation=True,
                             return_tensors="pt").input_ids
        toks = self.tokenizer.convert_ids_to_tokens(ids[0])
        idx = [next(i for i, t in enumerate(toks) if t == f"{w}</w>") for w in attend]
        self.capture.idx, self.capture.maps = (idx or None), []
        ctx = self.text(ids.to(self.device))[0]
        t = torch.tensor([999], device=self.device)
        eps = self.unet(noise, t, encoder_hidden_states=ctx).sample
        img = self.vae.decode((noise - self._s1a * eps) / self._sa).sample[0].float()
        if self.device.type == "mps":
            torch.mps.synchronize()
        # Everything after the model runs on CPU: it is cheap at 512px, and it
        # keeps quantile/argmax-style ops off MPS, where coverage is patchy.
        img = ((img.clamp(-1, 1) + 1) / 2).cpu()
        maps = []
        if idx:
            m = torch.stack([F.interpolate(x[None], size=self.size, mode="bilinear")[0]
                             for x in self.capture.maps]).mean(0)
            maps = [mi.cpu() for mi in m]
        self.capture.idx = None
        return img, maps

    @staticmethod
    def find_eyes(eye_map: torch.Tensor) -> tuple[tuple[float, float], tuple[float, float]]:
        m = _blur(eye_map, 6.0)
        h, w = m.shape
        y1, x1 = divmod(int(m.argmax()), w)
        r = 0.08 * w
        yy, xx = torch.meshgrid(torch.arange(h, device=m.device), torch.arange(w, device=m.device),
                                indexing="ij")
        m2 = m.masked_fill(((xx - x1) ** 2 + (yy - y1) ** 2) < r * r, float("-inf"))
        # The second eye must sit beside the first, not above or below it.
        m2 = m2.masked_fill((yy - y1).abs() > 0.12 * h, float("-inf"))
        y2, x2 = divmod(int(m2.argmax()), w)
        a, b = sorted([(float(x1), float(y1)), (float(x2), float(y2))])
        return a, b

    @staticmethod
    def region_mask(base: torch.Tensor, variant: torch.Tensor, prior: torch.Tensor,
                    sigma: float) -> torch.Tensor:
        """Soft alpha: where the variant differs from the base, inside a prior region."""
        diff = _blur((variant - base).abs().mean(0), sigma)
        diff = diff * prior
        if diff.max() < 1e-6:
            return prior
        d = (diff / diff.quantile(0.995).clamp_min(1e-6)).clamp(0, 1)
        # Close small holes and feather the edge so the paste never shows a seam.
        d = _blur((d > 0.25).float(), sigma)
        return (d * 1.6).clamp(0, 1) * prior.clamp(0, 1).sqrt()

    @staticmethod
    def sclera(img: torch.Tensor, core: torch.Tensor) -> float:
        """Fraction of the eye core that is bright, unsaturated white.

        Open eyes and the failure mode -- blank pupil-less eyes -- both show a
        lot of sclera; a shut eyelid shows almost none.
        """
        px = img[:, core]
        bright = px.min(0).values > 0.78
        flat = (px.max(0).values - px.min(0).values) < 0.12
        return float((bright & flat).float().mean())

    @torch.no_grad()
    def best_blink(self, identity: str, emotion: str, noise: torch.Tensor,
                   core: torch.Tensor) -> tuple[torch.Tensor, float]:
        tries = [self.prompt(identity, emotion, "eyes_closed"),
                 self.prompt(identity, "neutral", "eyes_closed"),
                 self.prompt(identity, "sleepy", "eyes_closed").replace(
                     "eyes closed", "eyes peacefully closed, sleeping")]
        best = None
        for p in tries:
            img, _ = self.render(p, noise)
            sc = self.sclera(img, core)
            if best is None or sc < best[1]:
                best = (img, sc)
            if sc < 0.02:
                break
        return best

    @torch.no_grad()
    def build(self, identity: str, out_dir: Path, seed: int = 3,
              emotions: list[str] | None = None, quality: int = 88) -> dict:
        emotions = emotions or EMOTION_AXES
        out_dir.mkdir(parents=True, exist_ok=True)
        n = self.size // 8
        g = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(1, 4, n, n, generator=g).to(self.device, self.dtype)
        t0 = time.perf_counter()
        manifest = {"identity": identity, "seed": seed, "size": self.size,
                    "emotions": {}, "model": "stabilityai/sd-turbo + taesd"}
        ref = None
        # Neutral first: its eyes are the most reliably detected, and fixed
        # noise keeps the face in the same place for every other emotion.
        for e in sorted(emotions, key=lambda x: x != "neutral"):
            base, (eye_map,) = self.render(self.prompt(identity, e, "base"), noise, ["eyes"])
            (lx, ly), (rx, ry) = self.find_eyes(eye_map)
            if ref is not None:
                tol = 0.25 * (ref[1][0] - ref[0][0])
                if max(abs(lx - ref[0][0]), abs(ly - ref[0][1]),
                       abs(rx - ref[1][0]), abs(ry - ref[1][1])) > tol:
                    (lx, ly), (rx, ry) = ref     # e.g. "sleepy" half-closed eyes
            else:
                ref = ((lx, ly), (rx, ry))
            d = max(rx - lx, 0.08 * self.size)                    # inter-eye distance
            mx, my = (lx + rx) / 2, (ly + ry) / 2 + 0.95 * d      # anime facial proportion
            S, dev = self.size, "cpu"
            mouth_prior = _ellipse(S, S, mx, my, 0.55 * d, 0.42 * d, dev)
            eye_prior = torch.maximum(_ellipse(S, S, lx, ly, 0.42 * d, 0.32 * d, dev),
                                      _ellipse(S, S, rx, ry, 0.42 * d, 0.32 * d, dev))
            entry = {"base": f"{e}/base.jpg", "eyes": [[lx, ly], [rx, ry]], "mouth": [mx, my],
                     "layers": {}}
            (out_dir / e).mkdir(exist_ok=True)
            Image.fromarray(_u8(base)).save(out_dir / e / "base.jpg", quality=quality)
            core = (torch.maximum(_ellipse(S, S, lx, ly, 0.22 * d, 0.14 * d, dev),
                                  _ellipse(S, S, rx, ry, 0.22 * d, 0.14 * d, dev)) > 0)
            for v, prior in (("mouth_open", mouth_prior), ("mouth_round", mouth_prior),
                             ("eyes_closed", eye_prior)):
                if v == "eyes_closed":
                    img, score = self.best_blink(identity, e, noise, core)
                    entry["blink_white"] = round(score, 3)
                else:
                    img, _ = self.render(self.prompt(identity, e, v), noise)
                alpha = self.region_mask(base, img, prior, sigma=0.04 * d)
                ys, xs = torch.nonzero(alpha > 0.01, as_tuple=True)
                if len(ys) == 0:
                    continue
                y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
                rgba = torch.cat([img, alpha[None]], 0)[:, y0:y1, x0:x1]
                Image.fromarray(_u8(rgba), "RGBA").save(out_dir / e / f"{v}.png", optimize=True)
                entry["layers"][v] = {"file": f"{e}/{v}.png", "x": x0, "y": y0}
            manifest["emotions"][e] = entry
            print(f"  {e:<9} blink-white {entry.get('blink_white', '-')!s:<6} eyes ({lx:.0f},{ly:.0f}) ({rx:.0f},{ry:.0f})  layers {list(entry['layers'])}")
        manifest["build_s"] = round(time.perf_counter() - t0, 2)
        manifest["device"] = self.device.type
        (out_dir / "atlas.json").write_text(json.dumps(manifest, indent=1))
        return manifest


def _u8(x: torch.Tensor) -> np.ndarray:
    return (x.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:48] or "character"


def update_index(root: Path) -> None:
    items = []
    for f in sorted(root.glob("*/atlas.json")):
        m = json.loads(f.read_text())
        items.append({"name": f.parent.name, "identity": m["identity"], "seed": m["seed"]})
    (root / "index.json").write_text(json.dumps(items, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-render a character sprite atlas")
    ap.add_argument("prompt", help='character description, e.g. "red-haired fox girl, green eyes"')
    ap.add_argument("--name", help="folder name (default: from the prompt)")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--device", help="cuda | mps | cpu (default: best available)")
    ap.add_argument("--model", default="stabilityai/sd-turbo")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[3] / "web" / "atlas"))
    a = ap.parse_args()

    root = Path(a.out)
    b = AtlasBuilder(a.model, size=a.size, device=a.device)
    name = a.name or slugify(a.prompt)
    print(f"building '{name}' on {b.device.type} ...")
    m = b.build(a.prompt, root / name, seed=a.seed)
    update_index(root)
    print(f"done in {m['build_s']} s -> {root / name}")


if __name__ == "__main__":
    main()
