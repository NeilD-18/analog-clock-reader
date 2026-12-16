"""Paired stress tests. Each intervention starts from the original held-out crop."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from .evaluate import photo_data, test_data
from .model import metrics, preprocess
from .polar import unwrap
from .predict import NAMES, predict, reader


def perturb(x, which):
    if which == "clean":
        return x
    if which == "offset":
        return np.pad(x, ((0, 0), (0, 0), (8, 0), (0, 0)), mode="edge")[
            :, :, :128
        ].copy()
    out = []
    for sample, angle in zip(
        x, np.random.default_rng(2140).uniform(0, 2 * np.pi, len(x))
    ):
        img = Image.fromarray(sample)
        if which == "tilt":
            img = img.rotate(-12, Image.Resampling.BICUBIC, fillcolor=(128,) * 3)
        elif which == "seconds":
            ImageDraw.Draw(img).line(
                [(64, 64), (64 + 48 * np.sin(angle), 64 - 48 * np.cos(angle))],
                fill=(195, 35, 26),
                width=2,
            )
        else:
            raise ValueError(which)
        out.append(np.asarray(img))
    return np.stack(out)


def independent(out):
    # Pick a peak per hand at the same 3-degree spacing as the polar reader.
    h, m = out.argmax(2).unbind(1)
    minute = ((m + 1) // 2) % 60
    hour = (h / 10 - minute / 60).round().long() % 12
    return torch.stack((hour, minute), 1)


@torch.inference_mode()
def run(name):
    model = reader(name)
    report = {}
    x, y, rows = test_data()
    for condition in ["clean", "offset", "tilt", "seconds"]:
        pred = predict(model, perturb(x, condition))
        report[condition] = metrics(pred, y)
        if condition != "clean":
            continue
        labels = {
            style: np.array([r["style"] == style for r in rows])
            for style in ("arabic", "roman", "ticks")
        }
        labels["low_tilt"] = np.array([abs(r["tilt"]) <= 3 for r in rows])
        labels["high_tilt"] = ~labels["low_tilt"]
        diff = (y[:, 0] * 30 - y[:, 1] * 5.5 + 180) % 360 - 180
        labels["overlap"] = diff.abs().numpy() <= 15
        labels["separated"] = ~labels["overlap"]
        for group, mask in labels.items():
            report[group] = dict(n=int(mask.sum()), **metrics(pred[mask], y[mask]))
    if name == "polar":
        for split, (inputs, labels, _) in (
            ("synthetic", (x, y, rows)),
            ("photos", photo_data()),
        ):
            out = torch.cat(
                [
                    model(unwrap(preprocess(b)))
                    for b in torch.from_numpy(inputs).split(64)
                ]
            )
            report["independent_" + split] = metrics(independent(out), labels)
    Path(f"results/diagnostics_{name}.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(name, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=(*NAMES, "all"), default="all")
    args = p.parse_args()
    torch.set_num_threads(4)
    for name in NAMES if args.model == "all" else [args.model]:
        run(name)
