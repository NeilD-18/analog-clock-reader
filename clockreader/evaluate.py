"""Score fixed checkpoints on the held-out renders and the frozen photo manifest."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .model import metrics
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


def test_data():
    data = np.load("data/clocks.npz")
    start = len(data["y"]) * 9 // 10
    return (
        data["x"][start:],
        torch.from_numpy(data["y"][start:]),
        [
            {"id": int(seed), "style": style, "tilt": float(tilt)}
            for seed, style, tilt in zip(
                data["seed"][start:], data["style"][start:], data["tilt"][start:]
            )
        ],
    )


def photo_data():
    with open("photos/manifest.csv", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    x = np.stack([image_array(Path("photos") / r["file"]) for r in rows])
    y = torch.tensor([[int(r["hour"]) % 12, int(r["minute"])] for r in rows])
    return x, y, [{"id": r["file"]} for r in rows]


def summarize(pred, truth):
    h = pred[:, 0] == truth[:, 0]
    d = abs((pred[:, 1] - truth[:, 1] + 30) % 60 - 30)
    return np.stack([h, d <= 5, d == 0, d, h & (d == 0)], 1).astype(float)


def interval(v):
    # Resample image indices jointly for paired differences.
    rng = np.random.default_rng(2140)
    boot = np.concatenate(
        [v[rng.integers(len(v), size=(100, len(v)))].mean(1) for _ in range(100)]
    )
    bounds = np.percentile(boot, [2.5, 97.5], axis=0)
    return dict(zip(["hour", "within5", "minute", "mae", "both"], bounds.T.tolist()))


def evaluate(split, x, y, rows, names):
    scores, per_image = {}, {}
    for name in names:
        model = reader(name)
        pred = predict(model, x)
        vals = summarize(pred.numpy(), y.numpy())
        per_image[name] = vals
        scores[name] = dict(n=len(y), **metrics(pred, y), interval=interval(vals))
        for row, actual, estimate, vals_i in zip(rows, y, pred, vals):
            row.update(actual=format_time(actual))
            row[name] = format_time(estimate)
            row[name + "_error"] = int(vals_i[3])
        print(split, name, metrics(pred, y))
    if "circle1" in names and "class1" in names:
        diff = per_image["circle1"] - per_image["class1"]
        scores["circle_minus_class"] = {"interval": interval(diff)}
    for base, adapted in zip((*NAMES, *RESNET), (*ADAPTED, *RESNET_FT)):
        if base in per_image and adapted in per_image:
            diff = per_image[adapted] - per_image[base]
            scores[adapted + "_minus_base"] = {"interval": interval(diff)}
    for frozen, last in (RESNET, RESNET_FT):
        if frozen in per_image and last in per_image:
            scores[last + "_minus_frozen"] = {
                "interval": interval(per_image[last] - per_image[frozen])
            }
    with open(f"results/{split}.csv", "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=rows[0].keys(),
            lineterminator="\n" if split not in ("photos", "synthetic") else "\r\n",
        )
        w.writeheader()
        w.writerows(rows)
    Path(f"results/{split}.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--split",
        choices=["photos", "synthetic", "adapted", "resnet", "all"],
        default="all",
    )
    args = p.parse_args()
    Path("results").mkdir(exist_ok=True)
    if args.split in ("synthetic", "all"):
        evaluate("synthetic", *test_data(), NAMES)
    if args.split in ("photos", "all"):
        evaluate("photos", *photo_data(), NAMES)
    if args.split == "adapted":
        evaluate("adapted", *photo_data(), (*NAMES, *ADAPTED))
    if args.split == "resnet":
        torch.set_num_threads(4)
        evaluate("resnet_synthetic", *test_data(), RESNET)
        evaluate("resnet_photos", *photo_data(), (*RESNET, *RESNET_FT))
