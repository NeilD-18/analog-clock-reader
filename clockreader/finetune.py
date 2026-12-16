"""Fine-tune each synthetic checkpoint on 90 photos. No test data are read."""

import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .model import decode, loss, metrics, preprocess
from .polar import PolarNet, decode_polar, scores, unwrap
from .predict import NAMES, image_array, reader


def dataset(split):
    if split not in ("train", "val"):
        raise ValueError(split)
    root = Path("adaptation")
    with (root / "manifest.csv").open(encoding="utf8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    images = np.stack([image_array(root / r["file"]) for r in rows])
    labels = torch.tensor([[int(r["hour"]) % 12, int(r["minute"])] for r in rows])
    return preprocess(torch.from_numpy(images)), labels


def objective(model, x, y):
    if isinstance(model, PolarNet):
        out = model(unwrap(x))
        return F.cross_entropy(scores(out), 60 * y[:, 0] + y[:, 1]), out
    out = model(x)
    return loss(out, y), out


def fit(name, train, validation, epochs=12, seed=2140):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = reader(name)
    polar = isinstance(model, PolarNet)
    lr = 0.0003 if polar else 0.0001
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    x, y = train
    xv, yv = validation
    best = float("inf")
    Path("results").mkdir(exist_ok=True)
    with open(f"results/{name}_ft.csv", "w", newline="") as f:
        for epoch in range(epochs + 1):
            # Record epoch zero for reference. Select only among updated models.
            total = 0.0
            if epoch:
                model.train()
                for ids in torch.randperm(len(y), generator=rng).split(18):
                    jitter = torch.rand(2, len(ids), 1, 1, 1, generator=rng) * 0.2 - 0.1
                    aug = (x[ids] * (1 + jitter[0]) + jitter[1]).clamp(-1, 1)
                    opt.zero_grad(set_to_none=True)
                    cost, _ = objective(model, aug, y[ids])
                    cost.backward()
                    opt.step()
                    total += cost.item() * len(ids)
            model.eval()
            with torch.no_grad():
                val, out = objective(model, xv, yv)
                pred = decode_polar(out) if polar else decode(out)
                row = dict(
                    epoch=epoch,
                    train=total / len(y) if epoch else None,
                    val=val.item(),
                    **metrics(pred, yv),
                )
            if not epoch:
                writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            elif row["val"] < best:
                best = row["val"]
                torch.save(
                    {
                        "head": "polar" if polar else model.head,
                        "grid": 1,
                        "base": name,
                        "epoch": epoch,
                        "seed": seed,
                        "lr": lr,
                        "weights": model.state_dict(),
                    },
                    f"models/{name}_ft.pt",
                )
            writer.writerow(row)
            f.flush()
            print(name, epoch, "validation loss", row["val"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    train, val = dataset("train"), dataset("val")
    for name in NAMES:
        fit(name, train, val)
