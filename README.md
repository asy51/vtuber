# Live VTuber Avatar — distilled LDM at 60 fps

A live avatar driven by a **single-step latent diffusion model**, small enough
for a phone GPU and fast enough for 60 fps. Expression comes from mic, chat,
hotkeys and webcam simultaneously; identity comes from a free-text prompt that
can change while the stream runs.

Everything below marked *measured* was measured on an RTX 3080 by
`vtuber-bench`. Phone figures are projections and labelled as such.

---

## The actual problem

60 fps means **16.67 ms per frame**. A single-step distilled UNet at 256px costs
~7 GFLOPs, which on a flagship phone GPU is ~6 ms — so one diffusion step per
frame *looks* affordable on paper, and is not, for two reasons this project is
built around.

**1. These models are launch-bound, not compute-bound.** A 9.7 GFLOP keyframe
should take 0.28 ms on a 3080. It takes 16.5 ms. The model is ~130 tiny kernels,
each a few microseconds of work behind a few microseconds of dispatch overhead.
FLOP budgets predict almost nothing here. *(measured)*

| keyframe tick (UNet + decoder, fp16) | p50 |
|---|---|
| eager | 16.51 ms |
| channels_last | 17.79 ms |
| **CUDA graph (one submission)** | **3.65 ms** |

**2. Not every frame should be a diffusion step.** Diffusing all 60 leaves no
headroom and makes the avatar *boil* — consecutive independent samples resolve
ambiguous detail differently. So the runtime has two kinds of tick:

```
KF ──warp──warp──warp── KF ──warp──warp──warp── KF        60 fps output
▲                       ▲                       ▲
UNet + decoder @12Hz    (3.5 ms)                ...
warp ticks: flow net + resample last RGB frame  (0.5 ms)
```

A **keyframe** runs the UNet and decoder. A **warp tick** predicts a 32×32
motion field plus a blend mask, upsamples them, and resamples the last decoded
RGB frame — no UNet, no decoder, ~20× cheaper. Facial motion 16 ms apart is
smooth and low-frequency, so a coarse flow field loses almost nothing. An RGB
residual head covers what flow cannot: teeth appearing inside an opening mouth,
eyelids crossing an eye — disocclusions, where no source pixel exists.

*Measured, 600 frames, balanced preset @256px:*

| | keyframe p50 | warp p50 | overruns |
|---|---|---|---|
| eager | 17.14 ms | 2.82 ms | 8.50% |
| **CUDA graphs** | **3.49 ms** | **0.53 ms** | **0.00%** |

---

## Fast path vs slow path

The design question that decides everything else: *what updates at 60 Hz, and
what doesn't?*

| | carries | rate | cost |
|---|---|---|---|
| **FiLM control vector** | emotion, visemes, pose | 60 Hz | free (a 30-float vector) |
| **Cross-attention text** | identity, outfit, scene | ~0.1 Hz | 1.13 GFLOPs, off the hot path |

This is what makes **"any character from a text prompt"** affordable despite the
frame budget: the text encoder never runs during a frame. It runs when the
prompt string changes, and the runtime slerps between cached embeddings.

Two mechanisms keep it off the hot path:

- **Prompt atlas pre-warming.** Every emotion variant of the current identity is
  encoded during idle time, so a mood change is a dict lookup, not an encoder
  pass. *(tested: 120 frames through a full emotion transition → 1 prompt
  change, 0 new encoder calls)*
- **Schmitt-trigger hysteresis + minimum dwell.** A contested 50/50 emotion
  estimate would otherwise flap the prompt every frame. *(tested: 600 frames of
  deliberate 50/50 contention → 0 prompt changes)*
- **Idle re-warming on warp ticks.** The atlas is only valid while the *other*
  layers hold still — the moment a chat event adds a "confetti" layer, every
  emotion variant becomes a novel combination and costs an encoder pass on a
  keyframe again. A warp tick uses 0.54 ms of its 16.67 ms, and one encode is
  1.7 ms, so the atlas is rebuilt in that headroom. *(measured: atlas hits 3 → 7
  after an event, warp p50 unchanged at 0.54 ms, overruns still 0%)*

Crossfades use **per-token slerp, not lerp**. Lerp shrinks the embedding norm
mid-transition (19.6 → 13.9, a 29% drop), which the UNet reads as weaker
conditioning — the avatar visibly washes out halfway through every prompt change.

---

## Four inputs, one fused state

Every driver bids into the *same* named channel space with a weight, and fusion
is a weighted average rather than last-writer-wins.

| driver | owns | notes |
|---|---|---|
| **mic** | visemes | spectral F1/F2 proxy — no neural net, because >50 ms audio-to-mouth lag reads as dubbed |
| **chat** | mood, scene events | lexicon sentiment; stream events become *prompt layers* with a TTL ("confetti, sparkles", 6 s) |
| **hotkeys** | operator override | weight 4.0 beats everything, then decays |
| **webcam** | pose, blink, brow | consumes ARKit-style blendshapes, so MediaPipe/ARKit/VTuber capture apps all work |

Smoothing time constants differ per group, and the difference is doing
perceptual work: visemes 25 ms (instant), emotion 260 ms (or the face twitches
on classifier noise), pose a critically damped spring at 6 Hz (so the head has
inertia like a real neck). The exponential step is exact, so behaviour does not
change when `dt` varies — and it does, since a keyframe tick is 7× longer than
a warp tick.

The browser port is numerically identical to Python (both reach 0.617696 after
one time constant), which matters because the model was distilled against
control vectors produced by the Python code.

---

## Distillation

Four stages, ordered by real dependency. `vtuber-distill --stages ...` runs any
subset.

**1. Decoder** ← teacher VAE decoder. TAESD-class, 0.52M params, 2.86 GFLOPs.
Channel width tapers as resolution climbs, because a 3×3 conv at 256² costs 64×
the same conv at 32². Multi-scale L1 + a gradient-matching term, without which
the decoder satisfies L1 by going soft.

**2. Text tower** ← CLIP text tower, per-token cosine. 768→384 wide.

**3. The one-step UNet** — three losses, each covering the others' failure:
- *regression* onto a 4-step teacher sample: stable, gets structure right, but
  mode-averages into blur;
- *distribution matching (DMD)*: fixes the blur by matching distributions rather
  than samples, using the gap between the frozen teacher's score and a learned
  score of the student's own output — unstable from scratch, so it follows a
  regression warmup and regression then decays to 0.1 weight;
- *adversarial*, in latent space with projection conditioning: sharpens high
  frequencies and punishes prompt mismatch. Latent-space because it is 64× fewer
  positions and needs no decoder in the loop.

This stage also does the trick the control scheme rests on. The teacher is asked
for `"silver-haired anime girl, bright happy smile"`; the student is given
`"silver-haired anime girl"` **plus a control vector with `joy` set**. That
forces expression through the cheap 60 Hz FiLM path instead of the expensive
text path. The student also learns `prev_latent` temporal conditioning — without
it, consecutive keyframes are independent samples and the avatar boils.

**4. Flow net** — self-supervised from the trained keyframe model: render at
`c0` and at an interpolated `c_mid`, require the flow net to get from one to the
other. Edge-aware smoothness (facial motion is piecewise smooth) plus a mask
penalty, without which the net sets mask=0 and lets the residual head paint
frames directly — a tiny unconditional generator that generalises terribly.
Real video of the actual character is strictly better and drops in by replacing
`_make_triplet`.

### What's verified vs what needs a real teacher

`SyntheticTeacher` is a random-weight stand-in with the teacher interface, so
the whole pipeline runs and is testable without a multi-gigabyte download. It is
a harness, not a model, and `is_synthetic` marks it so no report can present its
output as a result.

Against it, *verified*: the UNet's regression loss drops **0.747 → 0.025** on a
fixed prompt+control map — far below the 0.798 unlearnable-target floor
(`E|N(0,1)|`), which is real evidence the FiLM control path and `prev_latent`
conditioning carry information. Decoder and flow losses descend. DMD stays
numerically bounded (critic O(1), no non-finite losses).

*Not verified, and cannot be without a real teacher*: image quality, DMD's
sharpness benefit, and text-tower cosine — the synthetic teacher's score
function and embeddings are random, so there is nothing meaningful to match.
**Run `--teacher stabilityai/sd-turbo` for anything you intend to look at.**

---

## Shipping to the browser

Three ONNX graphs, matching how the runtime calls them: `keyframe` (12 Hz),
`warp` (every other frame), `text` (on prompt change, lazily created).

Getting the bundle down took three things:

| | balanced @256px |
|---|---|
| fp32, full vocabulary | 201.7 MB |
| fp16 | 101.3 MB |
| **fp16 + vocabulary pruning** | **63.7 MB** |
| midrange @192px, same treatment | **31.8 MB** |

The text tower's 49408×384 embedding is 19M of its 26M parameters and was 76 MB
of that total — almost all dead weight, since a VTuber's prompt vocabulary is a
few thousand tokens. Pruning to the reachable rows beats quantising them
(`quantize_dynamic` cannot touch a `Gather` at all) and takes the tower
26.10M → 7.37M params.

Export is verified against eager torch at fp32 — comparing an fp16 graph to
fp32 torch would measure rounding, not export fidelity. The warp graph round
trips **bit-exact**; the keyframe graph lands at 1.8e-3.

---

## Quickstart: phone & laptop (Pixel 10 Pro, M2 MacBook)

Neither device can run a diffusion UNet at 60 fps: the Tensor G5 GPU is about
1.7 TFLOPS, roughly 1/20th of a 3080. So the pretrained model renders the character **once** as
layered sprites (10 emotions, each with mouth-open, mouth-round and eyes-closed
patches), and the device composites them every frame.

```bash
vtuber-atlas "red-haired fox girl, green eyes"     # ~4 s on a 3080; uses MPS on a Mac
vtuber-serve --host 0.0.0.0 --https                 # prints the phone URL
# phone:  https://<LAN-IP>:8017/avatar.html  -> Advanced -> Proceed (self-signed), Enable mic, Fullscreen
# Mac:    http://127.0.0.1:8017/avatar.html  (plain vtuber-serve is enough on localhost)
```

*Measured (headless Chromium, desktop):* 60 fps, 0.4 ms draw per frame, 2 MB per
character. Mic lip-sync, procedural blinks, breathing and sway all run on the device.
The mic needs HTTPS or localhost, hence `--https`. Over USB, `adb reverse tcp:8017 tcp:8017`
and opening `http://localhost:8017/avatar.html` also works.

The mouth and eye patches only change the face; hair and shading stay
still while talking. The builder finds the eyes from SD's cross-attention on the token
"eyes", places the mouth by facial proportion, and keeps only the pixels that
actually changed. It renders up to three prompts per blink and rejects candidates
that come out as blank white eyes instead of shut eyelids.

## Quickstart: pretrained model, live on a desktop GPU

```bash
uv pip install --python .venv/bin/python -e '.[live]'
vtuber-live                 # downloads SD-Turbo (~2.5 GB) + TAESD once; http://127.0.0.1:8017
vtuber-live --size 384      # smaller output, if 512 is too slow
```

SD-Turbo runs on the local GPU and frames stream to the browser over a
WebSocket. The noise stays fixed and each frame blends cached prompt
embeddings (10 emotions × mouth open/closed), so identity holds and expression
moves smoothly. *Measured on a 3080 at 512px: 38 ms render p50, ~22 fps end to end.*
It can't do head pose, blinks or per-viseme mouth shapes; those need the trained path below.

## Quickstart: distilled model

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/bin/python -e '.[export]'

vtuber-bench --preset balanced          # does it hold 60 fps, and where does time go
vtuber-distill --steps 2000 --teacher stabilityai/sd-turbo
vtuber-export --out web/models          # fp16 + pruned vocab, verified
vtuber-serve                            # http://127.0.0.1:8017
pytest -q                                # 44 tests
```

`vtuber-serve --host 0.0.0.0` to open it on a phone over your LAN. It sets
COOP/COEP because ONNX Runtime Web's wasm *fallback* needs SharedArrayBuffer,
and the fallback is what you hit on a device without WebGPU — the worst moment
to discover a header problem.

### Presets

| preset | output | keyframe | keyframe cost | flagship projection |
|---|---|---|---|---|
| `midrange` | 192px | 10 Hz | 3.14 GF | 2.62 ms — fits |
| `balanced` | 256px | 12 Hz | 9.72 GF | 8.10 ms — fits |
| `quality` | 384px | 15 Hz | 49.93 GF | 41.6 ms — desktop only |

`balanced` blows the frame on a *midrange* phone (21.6 ms projected), which is
why `midrange` exists. The bench prints `BLOWS FRAME` rather than hiding it.

---

## Layout

```
src/vtuber/
  config.py            budgets + device profiles; everything is sized against these
  models/              tiny_unet, tiny_decoder, flow_warp, text_encoder, blocks
  control/             state (smoothing), bus (fusion), prompt (atlas/hysteresis/slerp)
    drivers/           mic, chat, hotkey, webcam
  runtime/             engine (two tick kinds + governor), pipeline, serve
  distill/             stages, losses, teacher, discriminator, data, schedule, train
  export/              onnx_export, prune
  bench/               flops, latency, cli
web/                   index.html, app.js (engine), control.js (port of control/)
tests/                 44 tests; CUDA-dependent ones skip cleanly
```

`runtime/pipeline.py` groups each tick into one module deliberately: that is
simultaneously the unit of CUDA-graph capture and the unit of ONNX export, so
the thing benchmarked and the thing shipped are the same object.

---

## Honest limitations

- **No real distillation run has happened here.** The architecture, losses,
  export and runtime are built and tested; the weights in `web/models` are
  untrained. Image quality is entirely unvalidated.
- **No phone has been measured.** Every mobile number is measured FLOPs divided
  by an assumed sustained-throughput figure in `config.DEVICE_PROFILES`. Given
  that desktop latency is ~10× worse than its own FLOP projection because of
  launch overhead — and WebGPU dispatch is worse than CUDA's — **treat phone
  projections as a ceiling, not a prediction.** The CUDA-graph equivalent on
  WebGPU is far weaker, which is the single biggest open risk in this design.
- **The browser tokeniser is word-level, not CLIP BPE.** Fine for the demo,
  since the embedding was pruned to exactly that corpus and unknown words map to
  UNK. Ship real BPE merges before exposing a free-text box to users.
- **The mic's valence estimate is deliberately weak.** Pitch and energy track
  arousal but barely track valence, so the mic can say "excited" and is not
  trusted to say "happy" rather than "angry". Chat and hotkeys carry valence.
- **The flow net cannot invent motion** the keyframe model cannot already draw,
  since stage 4 is self-supervised. Real footage of the character is the fix.
- **Teacher/student latent sizes differ** (SD is 64×64 at 512px; `balanced` is
  32×32). `_resize_latent` bridges them, which is lossy in a way image resizing
  is not — latent channels are not spatially smooth. Prefer matching
  `latent_size` to the teacher and changing output resolution instead.
