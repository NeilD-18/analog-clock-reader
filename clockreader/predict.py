"""Run the released models on one cropped dial or an image batch."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from .model import decode, load, preprocess
from .polar import PolarNet, decode_polar, unwrap

NAMES = ("polar", "class1", "circle1")
ADAPTED = tuple(name + "_ft" for name in NAMES)
RESNET = ("resnet_frozen", "resnet_last")
RESNET_FT = tuple(name + "_ft" for name in RESNET)


def format_time(hm):
    h, m = map(int, hm)
    return f"{h or 12}:{m:02d}"


def image_array(source):
    with Image.open(source) as img:
        return np.array(
            ImageOps.exif_transpose(img)
            .convert("RGB")
            .resize((128, 128), Image.Resampling.LANCZOS)
        )


def reader(name):
    path = Path("models") / f"{name}.pt"
    if name in (*RESNET, *RESNET_FT):
        from .resnet import load_transfer

        return load_transfer(path)
    if name.removesuffix("_ft") != "polar":
        return load(path)
    net = PolarNet()
    net.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)["weights"]
    )
    return net.eval()


@torch.inference_mode()
def predict(model, images):
    result = []
    for b in torch.as_tensor(images).split(64):
        x = preprocess(b)
        if isinstance(model, PolarNet):
            result.append(decode_polar(model(unwrap(x))))
        else:
            result.append(decode(model(x)))
    return torch.cat(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path, nargs="+")
    p.add_argument(
        "--model",
        choices=(*NAMES, *ADAPTED, *RESNET, *RESNET_FT, "all"),
        default="polar",
    )
    args = p.parse_args()
    batch = np.stack([image_array(f) for f in args.image])
    for name in NAMES if args.model == "all" else [args.model]:
        for path, hm in zip(args.image, predict(reader(name), batch)):
            print(f"{path}  {name:8}  {format_time(hm)}")
