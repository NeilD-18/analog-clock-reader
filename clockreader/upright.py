"""Counterfactual: redraw the *same* test clocks at exactly zero rotation."""

import argparse
import json
from pathlib import Path

import numpy as np

from .evaluate import test_data
from .model import metrics
from .predict import NAMES, predict, reader
from .render import render


def upright():
    x, y, rows = test_data()
    for i, r in enumerate(rows):
        image, label, (style, tilt) = render(r["id"], rotation=0)
        assert label == tuple(y[i].tolist()) and style == r["style"] and tilt == 0
        x[i] = np.asarray(image)
    return x, y


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=(*NAMES, "all"), default="all")
    args = p.parse_args()
    x, y = upright()
    for name in NAMES if args.model == "all" else [args.model]:
        scores = metrics(predict(reader(name), x), y)
        print(name, scores, flush=True)
        Path(f"results/upright_{name}.json").write_text(
            json.dumps(scores, indent=2) + "\n"
        )
