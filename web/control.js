/**
 * Browser port of `vtuber.control`: the same channel layout, the same
 * smoothing time constants, the same prompt hysteresis.
 *
 * Keeping these in lockstep with the Python side matters because the model was
 * distilled against control vectors produced by that code. If the browser
 * smoothed differently, the FiLM path would see a distribution it was never
 * trained on -- most visibly as expression overshoot the Python runtime does
 * not have.
 */

export const EMOTION_AXES = ["neutral", "joy", "sad", "anger", "surprise",
  "fear", "disgust", "smug", "shy", "sleepy"];
export const VISEME_AXES = ["sil", "AI", "E", "O", "U", "MBP", "FV", "L", "WQ", "etc"];
export const POSE_AXES = ["yaw", "pitch", "roll", "lean_x", "lean_y",
  "blink_l", "blink_r", "brow_l", "brow_r", "breath"];

const VISEME_TAU = 0.025;    // instant, or lip-sync reads as dubbed
const EMOTION_TAU = 0.260;   // slow, or the face twitches on classifier noise
const POSE_FREQ = 6.0;       // spring, so the head has inertia
const POSE_DAMPING = 1.0;

export class ControlState {
  constructor() {
    this.n = EMOTION_AXES.length + VISEME_AXES.length + POSE_AXES.length;
    this.target = new Float32Array(this.n);
    this.value = new Float32Array(this.n);
    this.velocity = new Float32Array(this.n);
    this.slices = {
      emotion: [0, EMOTION_AXES.length],
      viseme: [EMOTION_AXES.length, EMOTION_AXES.length + VISEME_AXES.length],
      pose: [EMOTION_AXES.length + VISEME_AXES.length, this.n],
    };
    this.target[this.index("emotion", "neutral")] = 1.0;
    this.target[this.index("viseme", "sil")] = 1.0;
    this.value.set(this.target);
  }

  index(group, name) {
    const axes = { emotion: EMOTION_AXES, viseme: VISEME_AXES, pose: POSE_AXES }[group];
    return this.slices[group][0] + axes.indexOf(name);
  }

  setTarget(group, values) {
    const [a] = this.slices[group];
    for (let i = 0; i < values.length; i++) this.target[a + i] = values[i];
  }

  get(group) {
    const [a, b] = this.slices[group];
    return this.value.subarray(a, b);
  }

  step(dt) {
    this.#lowpass("viseme", VISEME_TAU, dt);
    this.#lowpass("emotion", EMOTION_TAU, dt);
    this.#spring("pose", POSE_FREQ, POSE_DAMPING, dt);
  }

  // Exact exponential step, so behaviour does not change when dt varies --
  // and it will, since a keyframe tick is several times longer than a warp.
  #lowpass(group, tau, dt) {
    const [a, b] = this.slices[group];
    const k = 1.0 - Math.exp(-dt / Math.max(tau, 1e-6));
    for (let i = a; i < b; i++) this.value[i] += (this.target[i] - this.value[i]) * k;
  }

  #spring(group, freq, damping, dt) {
    const [a, b] = this.slices[group];
    const w = 2 * Math.PI * freq;
    for (let i = a; i < b; i++) {
      const x = this.value[i] - this.target[i];
      let v = this.velocity[i];
      v += (-w * w * x - 2 * damping * w * v) * dt;
      this.value[i] = this.target[i] + x + v * dt;
      this.velocity[i] = v;
    }
  }

  /** The control vector the ONNX graphs consume. */
  vector() {
    const out = Float32Array.from(this.value);
    for (const group of ["emotion", "viseme"]) {
      const [a, b] = this.slices[group];
      let total = 0;
      for (let i = a; i < b; i++) { out[i] = Math.max(0, out[i]); total += out[i]; }
      if (total > 1e-6) for (let i = a; i < b; i++) out[i] /= total;
    }
    const [pa, pb] = this.slices.pose;
    for (let i = pa; i < pb; i++) out[i] = Math.min(1, Math.max(-1, out[i]));
    return out;
  }

  dominantEmotion() {
    const v = this.get("emotion");
    let best = 0;
    for (let i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
    return [EMOTION_AXES[best], v[best]];
  }
}

/**
 * Hotkey/UI driver with the same hold-then-decay behaviour as the Python one,
 * so a forgotten press eases out instead of freezing the face.
 */
export class HotkeyDriver {
  constructor({ weight = 4.0, hold = 1.5, decay = 1.0 } = {}) {
    Object.assign(this, { weight, hold, decay });
    this.emotion = new Float32Array(EMOTION_AXES.length);
    this.age = 1e9;
  }
  assert(name) {
    this.emotion.fill(0);
    this.emotion[EMOTION_AXES.indexOf(name)] = 1.0;
    this.age = 0;
  }
  poll(dt) {
    this.age += dt;
    if (this.age > this.hold + this.decay) return null;
    const w = this.age <= this.hold
      ? this.weight
      : this.weight * Math.max(0, 1 - (this.age - this.hold) / this.decay);
    return w > 1e-3 ? { emotion: [this.emotion, w] } : null;
  }
}

/**
 * Mic driver: a direct port of the Python spectral viseme estimator, run on
 * an AnalyserNode's frequency data. No network on this path -- audio-to-mouth
 * latency is the one budget a viewer notices immediately.
 */
export class MicDriver {
  constructor(analyser, { weight = 3.0 } = {}) {
    this.analyser = analyser;
    this.weight = weight;
    this.bins = new Float32Array(analyser.frequencyBinCount);
    this.openness = 0;
  }
  poll() {
    const a = this.analyser;
    a.getFloatFrequencyData(this.bins);          // dBFS per bin
    const nyquist = a.context.sampleRate / 2;
    const hzPerBin = nyquist / this.bins.length;
    const band = (lo, hi) => {
      let sum = 0;
      for (let i = Math.floor(lo / hzPerBin); i < Math.min(this.bins.length, hi / hzPerBin); i++) {
        sum += Math.pow(10, this.bins[i] / 20);   // back to linear magnitude
      }
      return sum;
    };
    const f1 = band(250, 900), f2 = band(900, 2600), hf = band(3500, 7500);
    const total = f1 + f2 + hf + 1e-9;

    let peak = -Infinity;
    for (const v of this.bins) if (v > peak) peak = v;
    const v = new Float32Array(VISEME_AXES.length);
    const idx = (n) => VISEME_AXES.indexOf(n);
    if (peak < -70) { v[idx("sil")] = 1; this.openness = 0; return { viseme: [v, this.weight] }; }

    const openness = Math.min(1, Math.max(0, (peak + 70) / 45));
    const hfRatio = hf / total, f2Ratio = f2 / (f1 + f2 + 1e-9);
    if (hfRatio > 0.45) v[idx("FV")] = 1;
    else if (f2Ratio > 0.62) { v[idx("E")] = f2Ratio; v[idx("AI")] = 1 - f2Ratio; }
    else if (f2Ratio < 0.34) { v[idx("U")] = 1 - f2Ratio; v[idx("O")] = f2Ratio; }
    else { v[idx("AI")] = 1 - Math.abs(f2Ratio - 0.48); v[idx("O")] = Math.abs(f2Ratio - 0.48); }

    for (let i = 0; i < v.length; i++) v[i] *= openness;
    let sum = 0; for (const x of v) sum += x;
    const residual = Math.max(0, 1 - sum);
    v[idx("MBP")] += residual * 0.35;
    v[idx("sil")] += residual * 0.65;
    this.openness = openness;
    return { viseme: [v, this.weight] };
  }
}

/** Weighted-average fusion, matching `vtuber.control.bus.ControlBus`. */
export class ControlBus {
  constructor(state) { this.state = state; this.drivers = []; }
  add(d) { this.drivers.push(d); return d; }
  poll(dt) {
    const acc = {}, wts = {};
    for (const d of this.drivers) {
      const bid = d.poll(dt);
      if (!bid) continue;
      for (const [group, [values, w]] of Object.entries(bid)) {
        if (w <= 0) continue;
        if (!acc[group]) { acc[group] = new Float32Array(values.length); wts[group] = 0; }
        for (let i = 0; i < values.length; i++) acc[group][i] += values[i] * w;
        wts[group] += w;
      }
    }
    for (const [group, total] of Object.entries(acc)) {
      const w = wts[group];
      if (w > 0) {
        for (let i = 0; i < total.length; i++) total[i] /= w;
        this.state.setTarget(group, total);
      }
    }
  }
}
