/**
 * Browser runtime. Mirrors `vtuber.runtime.engine`, with the same two tick
 * kinds and the same quality governor.
 *
 * Browser-specific concerns that the Python runtime does not have:
 *
 *  - **fp16 marshalling.** The shipped graphs are fp16 (half the download),
 *    but JS has no Float16Array, so every input is hand-packed into a
 *    Uint16Array and outputs unpacked. The converters below handle subnormals
 *    and overflow, and round half away from zero -- which keeps the error
 *    inside half an ULP (measured worst case 4.876e-4 against the 4.883e-4
 *    bound), though it is not round-to-nearest-even on exact ties.
 *  - **GridSample coverage.** `apply_warp` needs GridSample on the WebGPU
 *    execution provider. If session creation fails we degrade to
 *    keyframe-only rather than dying, and say so in the UI.
 *  - **rAF pacing.** We cannot ask for a 16.67 ms slot; we get whatever the
 *    compositor gives us. Keyframes are therefore scheduled on elapsed time,
 *    so a long frame does not shift the whole cadence.
 */

import { ControlState, ControlBus, HotkeyDriver, MicDriver, EMOTION_AXES } from "./control.js";

const $ = (id) => document.getElementById(id);
const logEl = $("log");
function log(msg) {
  logEl.textContent += msg + "\n";
  logEl.scrollTop = logEl.scrollHeight;
}

// -- fp16 <-> fp32 ---------------------------------------------------------

const _f32 = new Float32Array(1);
const _u32 = new Uint32Array(_f32.buffer);

function toHalf(v) {
  _f32[0] = v;
  const x = _u32[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = (x >>> 23) & 0xff;
  let mant = x & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);
  const e = exp - 127 + 15;
  if (e >= 0x1f) return sign | 0x7c00;
  if (e <= 0) {
    if (e < -10) return sign;
    mant |= 0x800000;
    let half = mant >>> (14 - e);
    if ((mant >>> (13 - e)) & 1) half += 1;
    return sign | half;
  }
  let half = sign | (e << 10) | (mant >>> 13);
  if (mant & 0x1000) half += 1;
  return half;
}

function fromHalf(h) {
  const sign = (h & 0x8000) ? -1 : 1;
  const exp = (h >>> 10) & 0x1f;
  const mant = h & 0x3ff;
  if (exp === 0) return sign * Math.pow(2, -24) * mant;
  if (exp === 0x1f) return mant ? NaN : sign * Infinity;
  return sign * Math.pow(2, exp - 25) * (1024 + mant);
}

function packHalf(f32arr) {
  const out = new Uint16Array(f32arr.length);
  for (let i = 0; i < f32arr.length; i++) out[i] = toHalf(f32arr[i]);
  return out;
}

// -- tensor helpers --------------------------------------------------------

class Dtyped {
  constructor(dtype) { this.dtype = dtype; }   // "float16" | "float32"
  make(data, dims) {
    if (this.dtype === "float16") return new ort.Tensor("float16", packHalf(data), dims);
    return new ort.Tensor("float32", data, dims);
  }
  read(tensor) {
    if (tensor.type !== "float16") return tensor.data;
    const out = new Float32Array(tensor.data.length);
    for (let i = 0; i < out.length; i++) out[i] = fromHalf(tensor.data[i]);
    return out;
  }
}

function gaussian(n, out) {
  // Box-Muller. crypto RNG is unnecessary here and much slower.
  out = out || new Float32Array(n);
  for (let i = 0; i < n; i += 2) {
    const u = Math.max(Math.random(), 1e-12), v = Math.random();
    const r = Math.sqrt(-2 * Math.log(u));
    out[i] = r * Math.cos(2 * Math.PI * v);
    if (i + 1 < n) out[i + 1] = r * Math.sin(2 * Math.PI * v);
  }
  return out;
}

/** Per-token slerp, matching `vtuber.control.prompt.slerp`. */
function slerpTokens(a, b, t, tokens, dim) {
  if (t <= 0) return a;
  if (t >= 1) return b;
  const out = new Float32Array(a.length);
  for (let k = 0; k < tokens; k++) {
    const o = k * dim;
    let na = 0, nb = 0, dot = 0;
    for (let i = 0; i < dim; i++) { na += a[o + i] * a[o + i]; nb += b[o + i] * b[o + i]; }
    na = Math.sqrt(na) || 1e-6; nb = Math.sqrt(nb) || 1e-6;
    for (let i = 0; i < dim; i++) dot += (a[o + i] / na) * (b[o + i] / nb);
    dot = Math.min(1 - 1e-6, Math.max(-1 + 1e-6, dot));
    const omega = Math.acos(dot), so = Math.sin(omega);
    if (Math.abs(so) < 1e-4) {
      for (let i = 0; i < dim; i++) out[o + i] = (1 - t) * a[o + i] + t * b[o + i];
    } else {
      const wa = Math.sin((1 - t) * omega) / so, wb = Math.sin(t * omega) / so;
      for (let i = 0; i < dim; i++) out[o + i] = wa * a[o + i] + wb * b[o + i];
    }
  }
  return out;
}

// -- the engine ------------------------------------------------------------

export class WebAvatarEngine {
  constructor(manifest, sessions, canvas) {
    this.m = manifest;
    this.sessions = sessions;
    this.canvas = canvas;
    this.ctx2d = canvas.getContext("2d");
    this.dt = new Dtyped(manifest.dtype || "float16");

    const { latent_ch, latent_size, image_size, ctx_dim, max_len, control_dim } = manifest;
    this.imageSize = image_size;
    canvas.width = canvas.height = image_size;

    this.latentN = latent_ch * latent_size * latent_size;
    this.noise = gaussian(this.latentN);
    this.prevLatent = new Float32Array(this.latentN);
    this.prevRgb = new Float32Array(3 * image_size * image_size);
    this.ctxN = max_len * ctx_dim;
    this.ctxData = new Float32Array(this.ctxN);
    this.ctxFrom = this.ctxData;
    this.ctxTo = this.ctxData;
    this.fade = 1;
    this.crossfade = 0.35;

    this.state = new ControlState();
    this.bus = new ControlBus(this.state);
    this.hotkeys = this.bus.add(new HotkeyDriver());
    this.controlAtKeyframe = this.state.vector();

    this.keyframeHz = manifest.keyframe_hz || 12;
    this.noisePersistence = 0.85;
    this.elapsed = 0;
    this.nextKeyframeAt = 0;
    this.havePrev = false;
    this.kfTimes = [];
    this.warpTimes = [];
    this.frames = 0;
    this.dropped = 0;
    this.encodes = 0;
    this.imageData = this.ctx2d.createImageData(image_size, image_size);
  }

  get framePeriodMs() { return 1000 / (this.m.target_fps || 60); }

  rotateNoise() {
    const a = this.noisePersistence, b = Math.sqrt(1 - a * a);
    const fresh = gaussian(this.latentN);
    for (let i = 0; i < this.latentN; i++) this.noise[i] = a * this.noise[i] + b * fresh[i];
  }

  async setContext(data) {
    this.ctxFrom = this.currentContext();
    this.ctxTo = data;
    this.fade = 0;
  }

  currentContext() {
    if (this.fade >= 1) return this.ctxTo;
    const s = this.fade * this.fade * (3 - 2 * this.fade);   // smoothstep
    return slerpTokens(this.ctxFrom, this.ctxTo, s, this.m.max_len, this.m.ctx_dim);
  }

  async keyframe(control) {
    this.rotateNoise();
    const { latent_ch, latent_size, max_len, ctx_dim, control_dim } = this.m;
    const d = this.dt;
    const feeds = {
      noise: d.make(this.noise, [1, latent_ch, latent_size, latent_size]),
      prev_latent: d.make(this.prevLatent, [1, latent_ch, latent_size, latent_size]),
      t: d.make(new Float32Array([999]), [1]),
      control: d.make(control, [1, control_dim]),
      ctx: d.make(this.currentContext(), [1, max_len, ctx_dim]),
    };
    const out = await this.sessions.keyframe.run(feeds);
    this.prevLatent = Float32Array.from(d.read(out.latent));
    this.prevRgb = Float32Array.from(d.read(out.rgb));
    this.havePrev = true;
  }

  async warp(controlPrev, controlNow, phase) {
    const { latent_ch, latent_size, control_dim } = this.m;
    const d = this.dt;
    const feeds = {
      prev_latent: d.make(this.prevLatent, [1, latent_ch, latent_size, latent_size]),
      prev_rgb: d.make(this.prevRgb, [1, 3, this.imageSize, this.imageSize]),
      control_prev: d.make(controlPrev, [1, control_dim]),
      control_now: d.make(controlNow, [1, control_dim]),
      phase: d.make(new Float32Array([phase]), [1]),
    };
    const out = await this.sessions.warp.run(feeds);
    return Float32Array.from(d.read(out.rgb));
  }

  /** (1,3,H,W) in [-1,1] -> canvas. */
  draw(rgb) {
    const n = this.imageSize * this.imageSize;
    const px = this.imageData.data;
    for (let i = 0; i < n; i++) {
      px[i * 4 + 0] = Math.min(255, Math.max(0, (rgb[i] + 1) * 127.5));
      px[i * 4 + 1] = Math.min(255, Math.max(0, (rgb[n + i] + 1) * 127.5));
      px[i * 4 + 2] = Math.min(255, Math.max(0, (rgb[2 * n + i] + 1) * 127.5));
      px[i * 4 + 3] = 255;
    }
    this.ctx2d.putImageData(this.imageData, 0, 0);
  }

  async tick(dt) {
    this.elapsed += dt;
    this.bus.poll(dt);
    this.state.step(dt);
    if (this.fade < 1) this.fade = Math.min(1, this.fade + dt / this.crossfade);

    const control = this.state.vector();
    const wantKeyframe = !this.havePrev || this.elapsed >= this.nextKeyframeAt
      || !this.sessions.warp;

    const t0 = performance.now();
    let rgb;
    if (wantKeyframe) {
      await this.keyframe(control);
      rgb = this.prevRgb;
      this.controlAtKeyframe = control;
      this.nextKeyframeAt = this.elapsed + 1 / this.keyframeHz;
    } else {
      const phase = Math.min(1, Math.max(0,
        1 - (this.nextKeyframeAt - this.elapsed) * this.keyframeHz));
      rgb = await this.warp(this.controlAtKeyframe, control, phase);
    }
    const ms = performance.now() - t0;

    this.draw(rgb);
    this.frames++;
    (wantKeyframe ? this.kfTimes : this.warpTimes).push(ms);
    if (this.kfTimes.length > 120) this.kfTimes.shift();
    if (this.warpTimes.length > 240) this.warpTimes.shift();
    if (ms > this.framePeriodMs) {
      this.dropped++;
      this.govern();
    }
    return { kind: wantKeyframe ? "keyframe" : "warp", ms };
  }

  /** Back off keyframe rate under sustained overrun, as the Python engine does. */
  govern() {
    const recent = this.kfTimes.slice(-8);
    if (recent.length < 8) return;
    const over = recent.filter((m) => m > this.framePeriodMs).length;
    if (over >= 2 && this.keyframeHz > 4) {
      this.keyframeHz = Math.max(4, this.keyframeHz * 0.8);
      log(`governor: keyframe rate -> ${this.keyframeHz.toFixed(1)} Hz`);
      this.kfTimes = this.kfTimes.slice(-4);
    }
  }

  static p50(xs) {
    if (!xs.length) return NaN;
    const s = [...xs].sort((a, b) => a - b);
    return s[Math.floor(s.length / 2)];
  }
}

// -- bootstrap -------------------------------------------------------------

async function createSession(url, name) {
  try {
    const s = await ort.InferenceSession.create(url, {
      executionProviders: ["webgpu"],
      graphOptimizationLevel: "all",
    });
    return s;
  } catch (err) {
    log(`! ${name} failed on webgpu (${err.message?.slice(0, 80)}); retrying on wasm`);
    try {
      return await ort.InferenceSession.create(url, { executionProviders: ["wasm"] });
    } catch (err2) {
      log(`! ${name} unavailable: ${err2.message?.slice(0, 90)}`);
      return null;
    }
  }
}

/**
 * Word-level tokeniser over the pruned vocabulary.
 *
 * This is NOT CLIP's BPE. It is sufficient for the demo because the shipped
 * embedding table was pruned to this exact corpus, so any word the avatar was
 * distilled on resolves correctly and anything else maps to UNK -- which is
 * the honest outcome for a token the model has no embedding for. Ship the real
 * BPE merge table (or precompute embeddings server-side) before exposing a
 * free-text prompt box to users.
 */
function tokenize(text, vocab, maxLen) {
  const ids = new Float32Array(maxLen).fill(vocab.unk);
  const words = text.toLowerCase().split(/[^a-z0-9]+/).filter(Boolean);
  ids[0] = vocab.bos ?? vocab.unk;
  let k = 1;
  for (const w of words) {
    if (k >= maxLen - 1) break;
    ids[k++] = vocab.words[w] ?? vocab.unk;
  }
  ids[Math.min(k, maxLen - 1)] = vocab.eos ?? vocab.unk;
  return ids;
}

async function main() {
  const badge = $("backend");
  if (!navigator.gpu) {
    badge.textContent = "no WebGPU";
    badge.className = "pill err";
    log("This browser has no WebGPU. Chrome 113+, Edge 113+, or Safari 18+ required.");
    return;
  }

  const manifest = await (await fetch("./models/manifest.json")).json();
  const vocab = await (await fetch("./models/vocab.json")).json().catch(() => null);
  log(`manifest: ${manifest.preset} @ ${manifest.image_size}px, keyframes ${manifest.keyframe_hz} Hz`);

  const pick = (name) => {
    const g = manifest.graphs.find((x) => x.name === name || x.name === `${name}_fp16`);
    return g ? `./models/${g.file}` : null;
  };
  const sessions = {
    keyframe: await createSession(pick("keyframe"), "keyframe"),
    warp: await createSession(pick("warp"), "warp"),
    text: vocab ? await createSession(pick("text"), "text") : null,
  };
  if (!sessions.keyframe) { badge.textContent = "failed"; badge.className = "pill err"; return; }
  if (!sessions.warp) {
    log("warp graph unavailable -> keyframe-only mode. Expect lower effective fps.");
  }

  badge.textContent = sessions.warp ? "webgpu ready" : "webgpu (no warp)";
  badge.className = "pill ok";

  const engine = new WebAvatarEngine(manifest, sessions, $("view"));
  $("s_budget").textContent = engine.framePeriodMs.toFixed(1) + " ms";

  // Emotion buttons.
  const emos = $("emos");
  EMOTION_AXES.forEach((name) => {
    const b = document.createElement("button");
    b.textContent = name;
    b.setAttribute("aria-pressed", "false");
    b.onclick = () => {
      engine.hotkeys.assert(name);
      [...emos.children].forEach((c) => c.setAttribute("aria-pressed", String(c === b)));
    };
    emos.appendChild(b);
  });
  // Number keys 1-9, 0 mirror the Python hotkey map.
  addEventListener("keydown", (e) => {
    const i = e.key === "0" ? 9 : parseInt(e.key, 10) - 1;
    if (i >= 0 && i < EMOTION_AXES.length) {
      engine.hotkeys.assert(EMOTION_AXES[i]);
      [...emos.children].forEach((c, k) => c.setAttribute("aria-pressed", String(k === i)));
    }
  });

  // Live control bars.
  const bars = $("bars");
  const barEls = EMOTION_AXES.map((name) => {
    const row = document.createElement("div");
    row.className = "bar";
    row.innerHTML = `<span>${name}</span><span><i></i></span>`;
    bars.appendChild(row);
    return row.querySelector("i");
  });

  $("kfhz").oninput = (e) => {
    engine.keyframeHz = +e.target.value;
    $("kfhzv").textContent = e.target.value;
  };
  $("persist").oninput = (e) => {
    engine.noisePersistence = +e.target.value;
    $("persistv").textContent = e.target.value;
  };

  // Prompt -> text encoder, only on change (never per frame).
  let lastPrompt = null;
  async function refreshPrompt() {
    const text = $("prompt").value.trim();
    if (!sessions.text || !vocab || text === lastPrompt) return;
    lastPrompt = text;
    const ids = tokenize(text, vocab, manifest.max_len);
    const tokens = new ort.Tensor("int64", BigInt64Array.from(ids, (v) => BigInt(v)),
                                  [1, manifest.max_len]);
    const out = await sessions.text.run({ tokens });
    await engine.setContext(Float32Array.from(engine.dt.read(out.ctx)));
    engine.encodes++;
    $("s_enc").textContent = engine.encodes;
    log(`encoded prompt (${text.length} chars)`);
  }
  $("prompt").onchange = refreshPrompt;
  await refreshPrompt();

  // Mic.
  $("mic").onclick = async () => {
    const btn = $("mic");
    if (btn.getAttribute("aria-pressed") === "true") return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const ac = new AudioContext({ sampleRate: 16000 });
      const src = ac.createMediaStreamSource(stream);
      const analyser = ac.createAnalyser();
      analyser.fftSize = 512;
      analyser.smoothingTimeConstant = 0;   // we do our own smoothing
      src.connect(analyser);
      engine.bus.add(new MicDriver(analyser));
      btn.setAttribute("aria-pressed", "true");
      btn.textContent = "mic on";
      log("mic enabled -> visemes live");
    } catch (err) {
      log("mic denied: " + err.message);
    }
  };

  // Main loop.
  let running = false, last = performance.now(), fpsAcc = [], busy = false;
  $("play").onclick = () => {
    running = !running;
    $("play").setAttribute("aria-pressed", String(running));
    $("play").textContent = running ? "Pause" : "Start";
    last = performance.now();
    if (running) requestAnimationFrame(loop);
  };

  async function loop(now) {
    if (!running) return;
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    // Never let two ticks overlap: ORT sessions are not reentrant, and a
    // queued second run would report fabricated timings.
    if (!busy) {
      busy = true;
      try { await engine.tick(dt); } catch (err) { log("tick error: " + err.message); running = false; }
      busy = false;
    }
    fpsAcc.push(dt);
    if (fpsAcc.length > 60) fpsAcc.shift();
    const mean = fpsAcc.reduce((a, b) => a + b, 0) / fpsAcc.length;
    $("s_fps").textContent = (1 / mean).toFixed(1);
    $("s_kf").textContent = WebAvatarEngine.p50(engine.kfTimes).toFixed(2) + " ms";
    $("s_warp").textContent = engine.warpTimes.length
      ? WebAvatarEngine.p50(engine.warpTimes).toFixed(2) + " ms" : "–";
    $("s_drop").textContent = `${engine.dropped} / ${engine.frames}`;
    const emo = engine.state.get("emotion");
    barEls.forEach((el, i) => { el.style.transform = `scaleX(${Math.max(0.01, emo[i])})`; });
    requestAnimationFrame(loop);
  }

  log("ready — press Start");
}

main().catch((e) => log("fatal: " + (e.stack || e.message)));
