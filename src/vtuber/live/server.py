"""`vtuber-live` -- serve the avatar rendered by a pretrained model on this GPU.

One port does both jobs: plain HTTP for the page under `web/`, and a
WebSocket at /ws for frames. The browser runs the same control code as the
WebGPU client (emotion buttons, hotkeys, mic -> visemes) and sends its fused
30-float control vector; the server answers each one with a JPEG.

Pull-based on purpose: the client only asks for frame N+1 after frame N has
arrived, so the stream paces itself to the GPU and never builds a backlog of
stale frames (which would read as input lag, the thing a VTuber notices most).
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import mimetypes
import threading
from http import HTTPStatus
from pathlib import Path

import numpy as np
from PIL import Image
from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.http11 import Response

from .renderer import LiveRenderer


def _static(root: Path):
    def process_request(connection, request):
        path = request.path.split("?", 1)[0]
        if path == "/ws":
            return None                                   # websocket upgrade
        if path == "/":
            path = "/live.html"
        f = (root / path.lstrip("/")).resolve()
        if root not in f.parents or not f.is_file():
            return connection.respond(HTTPStatus.NOT_FOUND, "not found\n")
        ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        if f.suffix == ".js":
            ctype = "text/javascript"
        body = f.read_bytes()
        headers = Headers([("Content-Type", ctype), ("Content-Length", str(len(body))),
                           ("Cache-Control", "no-store")])
        return Response(200, "OK", headers, body)
    return process_request


def main() -> None:
    ap = argparse.ArgumentParser(description="Live avatar from a pretrained one-step LDM")
    ap.add_argument("--model", default="stabilityai/sd-turbo")
    ap.add_argument("--decoder", default="madebyollin/taesd")
    ap.add_argument("--size", type=int, default=512, help="output px, multiple of 64")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--quality", type=int, default=85, help="JPEG quality")
    ap.add_argument("--no-cuda-graph", action="store_true")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[3] / "web"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8017)
    a = ap.parse_args()

    print(f"loading {a.model} + {a.decoder} @ {a.size}px ...")
    r = LiveRenderer(a.model, a.decoder, size=a.size, seed=a.seed,
                     cuda_graph=not a.no_cuda_graph)
    lock = threading.Lock()    # one GPU, one graph: frames never overlap

    def encode_jpeg(frame: np.ndarray) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(frame).save(buf, format="JPEG", quality=a.quality)
        return buf.getvalue()

    def frame_for(control) -> bytes:
        with lock:
            return encode_jpeg(r.render(np.asarray(control, dtype=np.float32)))

    def set_prompt(text: str) -> None:
        with lock:
            r.set_prompt(text)

    def reseed(seed: int) -> None:
        with lock:
            r.reseed(seed)

    async def handler(ws):
        async for raw in ws:
            msg = json.loads(raw)
            kind = msg.get("type")
            if kind == "prompt":
                await asyncio.to_thread(set_prompt, msg.get("text", ""))
                await ws.send(json.dumps({"type": "info", "prompt": r.prompt,
                                          "atlas_ms": round(r.stats.atlas_ms, 1),
                                          "seed": r.seed, "size": r.size}))
            elif kind == "seed":
                await asyncio.to_thread(reseed, int(msg.get("seed", r.seed + 1)))
                await ws.send(json.dumps({"type": "info", "seed": r.seed}))
            elif kind == "frame":
                jpeg = await asyncio.to_thread(frame_for, msg["control"])
                await ws.send(json.dumps({"type": "stats",
                                          "render_ms": round(r.stats.frame_ms[-1], 2),
                                          "p50": round(r.stats.p50(), 2)}))
                await ws.send(jpeg)

    async def run():
        async with serve(handler, a.host, a.port, process_request=_static(Path(a.root).resolve()),
                         max_size=2 ** 20):
            print(f"open http://{a.host}:{a.port}")
            await asyncio.Future()

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
