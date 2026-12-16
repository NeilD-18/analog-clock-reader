"""Serve the clock reader on loopback. Inputs are decoded in memory and never saved."""

import argparse
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from PIL import Image

from .predict import NAMES, format_time, image_array, predict, reader

ROOT = Path(__file__).resolve().parents[1]
STATIC = {"/": ROOT / "web/index.html"}
for directory in ["examples", "photos"]:
    for path in (ROOT / directory).glob("*.png"):
        STATIC["/" + directory + "/" + path.name] = path


class Handler(BaseHTTPRequestHandler):
    def send(self, data, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = STATIC.get(self.path)
        if not path:
            self.send_error(404)
            return
        self.send(
            path.read_bytes(),
            "text/html; charset=utf-8" if self.path == "/" else "image/png",
        )

    def do_POST(self):
        if self.path != "/read":
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 1_000_000:
                raise ValueError()
            batch = image_array(io.BytesIO(self.rfile.read(size)))[None]
        except (ValueError, OSError, Image.DecompressionBombError):
            self.send_error(400, "Expected a small clock crop")
            return
        answer = {
            k: format_time(predict(model, batch)[0])
            for k, model in self.server.models.items()
        }
        self.send(json.dumps(answer).encode(), "application/json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    torch.set_num_threads(2)
    Image.MAX_IMAGE_PIXELS = 1024**2
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.models = {k: reader(k) for k in NAMES if Path(f"models/{k}.pt").exists()}
        if "polar" not in server.models:
            p.error("Run from the repository root with models/polar.pt present.")
        print(f"Open http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
