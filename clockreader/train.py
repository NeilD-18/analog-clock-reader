"""Paired experiments with shared seeded training batches and validation selection."""

import argparse
import csv
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .model import ClockNet, decode, loss, metrics, preprocess


def train(head, grid, epochs, seed, device, data):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = ClockNet(head, grid).to(device, memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    a = np.load(data)
    n = len(a["y"]) * 8 // 10
    stop = len(a["y"]) * 9 // 10
    x = torch.from_numpy(a["x"][:stop]).to(device)
    y = torch.from_numpy(a["y"][:stop]).to(device)
    xv = preprocess(x[n:])
    name = f"{head}{grid}"
    best = float("inf")
    Path("results").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    with open(f"results/{name}.csv", "w") as f:
        for epoch in range(1, epochs + 1):
            start = monotonic()
            model.train()
            total = torch.zeros((), device=device)
            for idx in torch.randperm(n, generator=rng).split(64):
                idx = idx.to(device)
                batch = preprocess(x[idx])
                jitter = (
                    torch.rand(2, len(idx), 1, 1, 1, generator=rng).to(device) * 0.2
                    - 0.1
                )
                aug = ((1 + jitter[0]) * batch + jitter[1]).clamp(-1, 1)
                opt.zero_grad(set_to_none=True)
                cost = loss(model(aug), y[idx])
                cost.backward()
                opt.step()
                total += cost.detach() * len(idx)
            model.eval()
            with torch.no_grad():
                out = torch.cat([model(b) for b in xv.split(64)]).cpu()
                truth = y[n:].cpu()
                val = loss(out, truth).item()
                row = dict(
                    epoch=epoch,
                    train=total.item() / n,
                    val=val,
                    **metrics(decode(out), truth),
                    seconds=monotonic() - start,
                )
            if val < best:
                best = val
                torch.save(
                    {
                        "head": head,
                        "grid": grid,
                        "epoch": epoch,
                        "seed": seed,
                        "weights": model.state_dict(),
                    },
                    f"models/{name}.pt",
                )
            if epoch == 1:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(name, " ".join(f"{k}={v:.4f}" for k, v in row.items()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--head", choices=["class", "circle"], required=True)
    p.add_argument("--grid", type=int, choices=(1, 2, 4), default=1)
    p.add_argument("--seed", type=int, default=2140)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--data", default="data/clocks.npz")
    p.add_argument(
        "--device",
        default="cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu",
    )
    train(**vars(p.parse_args()))
