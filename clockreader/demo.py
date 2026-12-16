"""Serve the clock reader on loopback. Inputs are decoded in memory and never saved."""

import argparse
import io
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from PIL import Image

from .predict import (
    ADAPTED,
    NAMES,
    RESNET,
    RESNET_FT,
    format_time,
    image_array,
    predict,
    reader,
)

ROOT = Path(__file__).resolve().parents[1]
STATIC = {"/": ROOT / "web/index.html"}
for directory in ["examples", "photos"]:
    for path in (ROOT / directory).glob("*.png"):
        STATIC["/" + directory + "/" + path.name] = path


def load_readers():
    """Keep the primary reader available offline, even without ImageNet weights."""
    if not Path("models/polar_ft.pt").is_file():
        raise FileNotFoundError(
            "Run from the repository root with models/polar_ft.pt present."
        )
    names = (*NAMES, *ADAPTED)
    if any(Path(f"models/{name}.pt").is_file() for name in (*RESNET, *RESNET_FT)):
        from .resnet import WEIGHTS

        filename = WEIGHTS.url.split("/")[-1]
        local = ROOT / "data/torch/hub"
        if (
            "TORCH_HOME" not in os.environ
            and (local / "checkpoints" / filename).is_file()
        ):
            torch.hub.set_dir(str(local))
        if (Path(torch.hub.get_dir()) / "checkpoints" / filename).is_file():
            names += (*RESNET, *RESNET_FT)
    return {k: reader(k) for k in names if Path(f"models/{k}.pt").is_file()}


def read_crop(models, batch):
    return {k: format_time(predict(model, batch)[0]) for k, model in models.items()}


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
        answer = read_crop(self.server.models, batch)
        self.send(json.dumps(answer).encode(), "application/json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    torch.set_num_threads(2)
    Image.MAX_IMAGE_PIXELS = 1024**2
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        try:
            server.models = load_readers()
        except FileNotFoundError as exc:
            p.error(str(exc))
        print(f"Open http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
