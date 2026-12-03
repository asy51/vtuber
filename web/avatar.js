/**
 * Sprite-atlas avatar player. Runs on anything with a 2D canvas -- the whole
 * per-frame cost is ~8 drawImage calls at 512px, so a Tensor G5 or an M2 is
 * idle most of the frame. The diffusion model ran once, offline
 * (`vtuber-atlas`); this file only animates its output.
 *
 * Per frame:
 *   emotion   top-2 emotions from the smoothed control state, crossfaded
 *   mouth     mic visemes -> alpha of the "open" and "round" mouth patches
 *   eyes      procedural blinks -> alpha of the closed-eyes patch
 *   body      breathing, slow sway, a small bounce while talking
 *
 * Control smoothing is shared with the other clients (control.js), so a
 * hotkey press eases in over the same 260 ms everywhere.
 */

import { ControlState, ControlBus, HotkeyDriver, MicDriver,
         EMOTION_AXES, VISEME_AXES } from "./control.js";

const $ = (id) => document.getElementById(id);
const log = (m) => { $("log").textContent += m + "\n"; $("log").scrollTop = 1e9; };
const smoothstep = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

const state = new ControlState();
const bus = new ControlBus(state);
const hotkeys = bus.add(new HotkeyDriver({ hold: 4.0, decay: 1.5 }));
const canvas = $("view");
const ctx = canvas.getContext("2d", { alpha: false });

// -- atlas loading ---------------------------------------------------------

function loadImage(url) {
  return new Promise((ok, fail) => {
    const im = new Image();
    im.onload = () => (im.decode ? im.decode().then(() => ok(im), () => ok(im)) : ok(im));
    im.onerror = () => fail(new Error("failed to load " + url));
    im.src = url;
  });
}

let atlas = null;   // { size, emotions: { name: { base: Image, layers: { k: {img, x, y} } } } }

async function loadAtlas(name) {
  const root = `./atlas/${name}/`;
  const m = await (await fetch(root + "atlas.json", { cache: "no-store" })).json();
  const emotions = {};
  await Promise.all(Object.entries(m.emotions).map(async ([e, en]) => {
    const layers = {};
    await Promise.all(Object.entries(en.layers).map(async ([k, L]) => {
      layers[k] = { img: await loadImage(root + L.file), x: L.x, y: L.y };
    }));
    emotions[e] = { base: await loadImage(root + en.base), layers };
  }));
  atlas = { size: m.size, emotions, identity: m.identity };
  canvas.width = canvas.height = m.size;
  scratch.forEach((c) => { c.width = c.height = m.size; });
  log(`loaded "${m.identity}" (${Object.keys(emotions).length} emotions)`);
}

// Two offscreen layers: each holds one emotion's composite before crossfade.
const scratch = [document.createElement("canvas"), document.createElement("canvas")];
const sctx = scratch.map((c) => c.getContext("2d"));

// -- procedural blink ------------------------------------------------------

const blink = {
  next: 1.5, t: -1,
  // close 70 ms, hold 50 ms, open 110 ms: eyelids fall faster than they rise.
  value(now) {
    if (this.t < 0 && now >= this.next) this.t = now;
    if (this.t < 0) return 0;
    const k = now - this.t;
    if (k < 0.07) return k / 0.07;
    if (k < 0.12) return 1;
    if (k < 0.23) return 1 - (k - 0.12) / 0.11;
    this.t = -1;
    this.next = now + (Math.random() < 0.15 ? 0.25 : 2.2 + Math.random() * 3.8);   // sometimes a double blink
    return 0;
  },
};

// -- mouth from visemes ----------------------------------------------------

const V = (n) => VISEME_AXES.indexOf(n);
function mouth() {
  const v = state.vector().subarray(EMOTION_AXES.length, EMOTION_AXES.length + VISEME_AXES.length);
  let total = 0; for (const x of v) total += x;
  if (total < 1e-6) return { open: 0, round: 0, amount: 0 };
  const closed = (v[V("sil")] + v[V("MBP")]) / total;
  const amount = smoothstep(0.12, 0.55, 1 - closed);
  const roundish = v[V("O")] + v[V("U")] + v[V("WQ")];
  const voiced = Math.max(1e-6, total - v[V("sil")] - v[V("MBP")]);
  const r = Math.min(1, roundish / voiced);
  return { open: amount * (1 - r), round: amount * r, amount };
}

// -- frame -----------------------------------------------------------------

function composite(i, emotion, m, eyes) {
  const c = sctx[i], e = atlas.emotions[emotion] || atlas.emotions.neutral;
  c.globalAlpha = 1;
  c.drawImage(e.base, 0, 0);
  const layer = (k, a) => {
    const L = e.layers[k];
    if (!L || a < 0.02) return;
    c.globalAlpha = Math.min(1, a);
    c.drawImage(L.img, L.x, L.y);
  };
  layer("mouth_open", m.open);
  layer("mouth_round", m.round);
  layer("eyes_closed", eyes);
  c.globalAlpha = 1;
}

function draw(now) {
  const emo = state.get("emotion");
  let a = 0, b = 1;
  if (emo[b] > emo[a]) [a, b] = [b, a];
  for (let i = 2; i < emo.length; i++) {
    if (emo[i] > emo[a]) { b = a; a = i; } else if (emo[i] > emo[b]) b = i;
  }
  const wa = Math.max(0, emo[a]), wb = Math.max(0, emo[b]);
  const mix = wa + wb > 1e-6 ? wb / (wa + wb) : 0;

  const m = mouth(), eyes = blink.value(now);
  composite(0, EMOTION_AXES[a], m, eyes);
  if (mix > 0.02) composite(1, EMOTION_AXES[b], m, eyes);

  const S = atlas.size;
  // Idle life. Zoomed slightly so motion never reveals the canvas edge.
  const breathe = Math.sin(now * 2 * Math.PI / 4.2);
  const sway = Math.sin(now * 2 * Math.PI / 7.3) * 0.6 + Math.sin(now * 2 * Math.PI / 3.1) * 0.15;
  const bounce = -m.amount * 3.5;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, S, S);
  ctx.translate(S / 2, S * 0.95);                       // pivot near the shoulders
  ctx.rotate(sway * Math.PI / 180);
  ctx.scale(1.045, 1.045 + breathe * 0.004);
  ctx.translate(-S / 2, -S * 0.95 + breathe * 1.2 + bounce);
  ctx.drawImage(scratch[0], 0, 0);
  if (mix > 0.02) { ctx.globalAlpha = mix; ctx.drawImage(scratch[1], 0, 0); ctx.globalAlpha = 1; }

  $("mouthm").style.width = (m.amount * 100).toFixed(0) + "%";
}

// -- UI --------------------------------------------------------------------

const emos = $("emos");
const press = (i) => {
  hotkeys.assert(EMOTION_AXES[i]);
  [...emos.children].forEach((c, k) => c.setAttribute("aria-pressed", String(k === i)));
};
EMOTION_AXES.forEach((name, i) => {
  const btn = document.createElement("button");
  btn.textContent = name; btn.setAttribute("aria-pressed", "false"); btn.onclick = () => press(i);
  emos.appendChild(btn);
});
addEventListener("keydown", (e) => {
  const i = e.key === "0" ? 9 : parseInt(e.key, 10) - 1;
  if (i >= 0 && i < EMOTION_AXES.length) press(i);
});

$("mic").onclick = async () => {
  if ($("mic").getAttribute("aria-pressed") === "true") return;
  if (!window.isSecureContext) {
    log("mic needs https or localhost. On the phone: run `vtuber-serve --https`, " +
        "or connect over USB with `adb reverse tcp:8017 tcp:8017` and open http://localhost:8017.");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    const ac = new AudioContext();
    const analyser = ac.createAnalyser();
    analyser.fftSize = ac.sampleRate > 24000 ? 1024 : 512;   // keep ~30 Hz bins at 44.1/48 kHz
    analyser.smoothingTimeConstant = 0;
    ac.createMediaStreamSource(stream).connect(analyser);
    bus.add(new MicDriver(analyser));
    $("mic").setAttribute("aria-pressed", "true"); $("mic").textContent = "mic on";
    log("mic on -> lip-sync live");
  } catch (err) { log("mic denied: " + err.message); }
};

let wakeLock = null;
$("full").onclick = async () => {
  const st = $("stage");
  if (document.fullscreenElement) { await document.exitFullscreen(); return; }
  await st.requestFullscreen?.().catch(() => {});
  try { wakeLock = await navigator.wakeLock?.request("screen"); } catch {}
};

async function init() {
  let list = [];
  try { list = await (await fetch("./atlas/index.json", { cache: "no-store" })).json(); } catch {}
  if (!list.length) {
    log('no characters yet. Build one: vtuber-atlas "silver-haired anime girl, blue eyes"');
    return;
  }
  const sel = $("char");
  for (const c of list) {
    const o = document.createElement("option");
    o.value = c.name; o.textContent = c.identity; sel.appendChild(o);
  }
  const want = new URLSearchParams(location.search).get("c");
  if (want && list.some((c) => c.name === want)) sel.value = want;
  sel.onchange = async () => {
    await loadAtlas(sel.value);
    history.replaceState(null, "", "?c=" + encodeURIComponent(sel.value));
  };
  await loadAtlas(sel.value);

  let last = performance.now();
  const dts = [], draws = [];
  const frame = (t) => {
    const dt = Math.min(0.1, (t - last) / 1000); last = t;
    bus.poll(dt); state.step(dt);
    const t0 = performance.now();
    draw(t / 1000);
    draws.push(performance.now() - t0); if (draws.length > 120) draws.shift();
    dts.push(dt); if (dts.length > 60) dts.shift();
    if (dts.length === 60 && (t | 0) % 4 === 0) {
      const mean = dts.reduce((x, y) => x + y) / dts.length;
      $("s_fps").textContent = (1 / mean).toFixed(0);
      $("s_budget").textContent = (mean * 1000).toFixed(1) + " ms";
      $("s_draw").textContent = [...draws].sort((x, y) => x - y)[draws.length >> 1].toFixed(2) + " ms";
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

init().catch((e) => log("error: " + e.message));
