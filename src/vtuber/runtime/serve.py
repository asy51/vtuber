"""`vtuber-serve` -- static server for the WebGPU client.

Exists because the client cannot run from `file://`: ES module imports, the
`fetch` of manifest.json and the .onnx weights all require an http origin.

It also sets COOP/COEP. ONNX Runtime Web's wasm fallback needs
SharedArrayBuffer for its threaded build, and that is gated on cross-origin
isolation. The WebGPU path does not need it, but the fallback does -- and the
fallback is exactly what you hit on a device where WebGPU is missing, which is
the worst time to discover a header problem.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import socket
import socketserver
import ssl
import subprocess
from pathlib import Path

MIME_EXTRA = {
    ".onnx": "application/octet-stream",
    ".wasm": "application/wasm",
    ".mjs": "text/javascript",
    ".js": "text/javascript",
}


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        # The CDN script tag must survive COEP.
        self.send_header("Cross-Origin-Resource-Policy", "cross-origin")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def guess_type(self, path):
        ext = Path(str(path)).suffix.lower()
        return MIME_EXTRA.get(ext) or super().guess_type(path)

    def log_message(self, fmt, *args):
        if "404" in (fmt % args):
            super().log_message(fmt, *args)


def _lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))      # no packet is sent
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def _self_signed(ip: str) -> tuple[Path, Path]:
    """Mic access needs a secure context; plain http on a LAN IP is not one."""
    d = Path.home() / ".cache" / "vtuber"
    d.mkdir(parents=True, exist_ok=True)
    cert, key = d / f"cert-{ip}.pem", d / f"key-{ip}.pem"
    if not cert.exists():
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825",
                        "-keyout", str(key), "-out", str(cert), "-subj", "/CN=vtuber",
                        "-addext", f"subjectAltName=IP:{ip},DNS:localhost"],
                       check=True, capture_output=True)
    return cert, key


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve the WebGPU avatar client")
    ap.add_argument("--root", default="web")
    ap.add_argument("--port", type=int, default=8017)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--https", action="store_true",
                    help="self-signed TLS, so phones on the LAN can use the mic")
    a = ap.parse_args()

    root = Path(a.root).resolve()
    if not (root / "index.html").exists():
        raise SystemExit(f"no index.html under {root}")
    models = root / "models" / "manifest.json"
    if not models.exists():
        print(f"! {models} missing — run `vtuber-export --out {root/'models'}` first")

    handler = functools.partial(Handler, directory=str(root))
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer((a.host, a.port), handler) as httpd:
        scheme = "http"
        shown = a.host if a.host not in ("0.0.0.0", "") else _lan_ip()
        if a.https:
            cert, key = _self_signed(shown)
            sc = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            sc.load_cert_chain(cert, key)
            httpd.socket = sc.wrap_socket(httpd.socket, server_side=True)
            scheme = "https"
        print(f"serving {root}")
        print(f"  avatar (sprites, any device): {scheme}://{shown}:{a.port}/avatar.html")
        print(f"  WebGPU distilled client:      {scheme}://{shown}:{a.port}/")
        if a.host == "127.0.0.1":
            print("  (phone on the same Wi-Fi: add --host 0.0.0.0 --https)")
        elif a.https:
            print("  (self-signed: on the phone tap Advanced -> Proceed once)")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nstopped")


if __name__ == "__main__":
    main()
