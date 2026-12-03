/**
 * Thin client for `vtuber-live`: runs the same control stack as the WebGPU
 * client (control.js) locally, so hotkeys and mic stay zero-latency to the
 * control state, and asks the server for one frame at a time.
 */

import { ControlState, ControlBus, HotkeyDriver, MicDriver, EMOTION_AXES } from "./control.js";

const $ = (id) => document.getElementById(id);
const log = (m) => { $("log").textContent += m + "\n"; $("log").scrollTop = 1e9; };

const state = new ControlState();
const bus = new ControlBus(state);
const hotkeys = bus.add(new HotkeyDriver());
const ctx2d = $("view").getContext("2d");

const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
ws.binaryType = "blob";
let inflight = false, sentAt = 0, running = false, seed = 0;
const frameTimes = [];

ws.onopen = () => {
  $("conn").textContent = "connected"; $("conn").className = "pill ok";
  sendPrompt();
};
ws.onclose = () => { $("conn").textContent = "disconnected"; $("conn").className = "pill err"; };
ws.onmessage = async (ev) => {
  if (typeof ev.data === "string") {
    const m = JSON.parse(ev.data);
    if (m.type === "stats") $("s_render").textContent = m.p50.toFixed(1) + " ms";
    if (m.type === "info") {
      if (m.seed !== undefined) { seed = m.seed; $("s_seed").textContent = seed; }
      if (m.atlas_ms !== undefined) log(`prompt atlas built: 20 variants in ${m.atlas_ms} ms`);
      if (!running) requestFrame(true);   // show something while paused
    }
    return;
  }
  const bmp = await createImageBitmap(ev.data);
  const c = $("view");
  if (c.width !== bmp.width) { c.width = bmp.width; c.height = bmp.height; }
  ctx2d.drawImage(bmp, 0, 0);
  const now = performance.now();
  $("s_rtt").textContent = (now - sentAt).toFixed(0) + " ms";
  frameTimes.push(now); while (frameTimes.length > 30) frameTimes.shift();
  if (frameTimes.length > 1)
    $("s_fps").textContent = ((frameTimes.length - 1) * 1000 / (now - frameTimes[0])).toFixed(1);
  inflight = false;
};

function requestFrame(force = false) {
  if (ws.readyState !== WebSocket.OPEN || (inflight && !force)) return;
  inflight = true; sentAt = performance.now();
  ws.send(JSON.stringify({ type: "frame", control: Array.from(state.vector()) }));
}

function sendPrompt() {
  if (ws.readyState === WebSocket.OPEN)
    ws.send(JSON.stringify({ type: "prompt", text: $("prompt").value }));
}
$("prompt").onkeydown = (e) => { if (e.key === "Enter") sendPrompt(); };
$("prompt").onchange = sendPrompt;
$("reroll").onclick = () => ws.send(JSON.stringify({ type: "seed", seed: seed + 1 }));

// Emotion buttons + number keys.
const emos = $("emos");
const press = (i) => {
  hotkeys.assert(EMOTION_AXES[i]);
  [...emos.children].forEach((c, k) => c.setAttribute("aria-pressed", String(k === i)));
};
EMOTION_AXES.forEach((name, i) => {
  const b = document.createElement("button");
  b.textContent = name; b.setAttribute("aria-pressed", "false"); b.onclick = () => press(i);
  emos.appendChild(b);
});
addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT") return;
  const i = e.key === "0" ? 9 : parseInt(e.key, 10) - 1;
  if (i >= 0 && i < EMOTION_AXES.length) press(i);
});

const barEls = EMOTION_AXES.map((name) => {
  const row = document.createElement("div");
  row.className = "bar"; row.innerHTML = `<span>${name}</span><span><i></i></span>`;
  $("bars").appendChild(row);
  return row.querySelector("i");
});

$("mic").onclick = async () => {
  if ($("mic").getAttribute("aria-pressed") === "true") return;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const ac = new AudioContext({ sampleRate: 16000 });
    const analyser = ac.createAnalyser();
    analyser.fftSize = 512; analyser.smoothingTimeConstant = 0;
    ac.createMediaStreamSource(stream).connect(analyser);
    bus.add(new MicDriver(analyser));
    $("mic").setAttribute("aria-pressed", "true"); $("mic").textContent = "mic on";
    log("mic enabled -> mouth opens when you talk");
  } catch (err) { log("mic denied: " + err.message); }
};

$("play").onclick = () => {
  running = !running;
  $("play").setAttribute("aria-pressed", String(running));
  $("play").textContent = running ? "Pause" : "Start";
};

// Control state ticks at display rate; frames are requested whenever the GPU is free.
let last = performance.now();
function loop(now) {
  const dt = Math.min(0.1, (now - last) / 1000); last = now;
  bus.poll(dt); state.step(dt);
  const emo = state.get("emotion");
  barEls.forEach((el, i) => { el.style.transform = `scaleX(${Math.max(0.01, emo[i])})`; });
  if (running) requestFrame();
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
