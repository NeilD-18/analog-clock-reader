"""Two-stage ImageNet transfer for the same 12 + 60 clock classification task."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from .finetune import dataset
from .model import decode, loss, metrics, preprocess

WEIGHTS = ResNet18_Weights.IMAGENET1K_V1


class ResNetClock(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        base = resnet18(weights=WEIGHTS if pretrained else None, progress=False)
        self.prefix = nn.Sequential(*list(base.children())[:-3])
        self.layer4 = base.layer4
        self.pool = nn.Sequential(base.avgpool, nn.Flatten())
        self.head = nn.Linear(base.fc.in_features, 72)
        tr = WEIGHTS.transforms()
        self.register_buffer("mean", torch.tensor(tr.mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(tr.std).view(1, 3, 1, 1))
        self.configure(False)

    def configure(self, unfreeze):
        # Frozen batch norms must also keep their running statistics fixed.
        self.eval()
        self.prefix.requires_grad_(False)
        self.layer4.requires_grad_(unfreeze)
        self.head.requires_grad_(True)

    def encode(self, x):
        # Retain the entire 128 x 128 dial. The project's inputs are in [-1,1].
        return self.prefix(((x + 1) * 0.5 - self.mean) / self.std)

    def features(self, z):
        return self.pool(self.layer4(z))

    def forward(self, x):
        return self.head(self.features(self.encode(x)))


def restore(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["weights"] != WEIGHTS.name:
        raise ValueError("ImageNet weights do not match checkpoint")
    model.head.load_state_dict(state["head"])
    if "layer4" in state:
        model.layer4.load_state_dict(state["layer4"])
    return model.eval()


def load_transfer(path):
    return restore(ResNetClock(), path)


@torch.no_grad()
def cached(model, x, device, batch=64):
    """Compute once while layers 1-3 and all pretrained BN statistics are fixed."""
    model.eval()
    parts = []
    for i, b in enumerate(x.split(batch)):
        if x.dtype == torch.uint8:
            b = preprocess(b)
        parts.append(model.encode(b.to(device)).contiguous())
        if (i + 1) % 25 == 0:
            print("Encoded", (i + 1) * batch, "of", len(x), flush=True)
    return torch.cat(parts)


def train_stage(model, name, train, val, *, unfreeze, epochs, seed=2140, photos=False):
    model.configure(unfreeze)
    x, y = train
    xv, yv = val
    head_lr = 1e-4 if photos else 1e-3
    groups = [{"params": model.head.parameters(), "lr": head_lr}]
    if unfreeze:
        groups.append({"params": model.layer4.parameters(), "lr": head_lr / 10})
    else:
        with torch.no_grad():
            x, xv = [
                torch.cat([model.features(b) for b in z.split(64)]) for z in (x, xv)
            ]
    opt = torch.optim.Adam(groups)
    rng = torch.Generator().manual_seed(seed)
    path = Path("models") / f"{name}.pt"
    best = float("inf")

    def classify(z):
        return model.head(model.features(z) if unfreeze else z)

    with open(f"results/{name}.csv", "w", newline="") as f:
        for epoch in range(1, epochs + 1):
            model.head.train()
            model.layer4.train(unfreeze)
            total = torch.zeros((), device=x.device)
            for idx in torch.randperm(len(y), generator=rng).split(
                18 if photos else 64
            ):
                idx = idx.to(x.device)
                opt.zero_grad(set_to_none=True)
                cost = loss(classify(x[idx]), y[idx])
                cost.backward()
                opt.step()
                total += cost.detach() * len(idx)
            model.eval()
            with torch.no_grad():
                out = torch.cat([classify(z) for z in xv.split(64)]).cpu()
                truth = yv.cpu()
                row = dict(
                    epoch=epoch,
                    train=total.item() / len(y),
                    val=loss(out, truth).item(),
                    **metrics(decode(out), truth),
                )
            if row["val"] < best:
                best = row["val"]
                state = {
                    "epoch": epoch,
                    "seed": seed,
                    "weights": WEIGHTS.name,
                    "head": model.head.state_dict(),
                    "head_lr": head_lr,
                }
                if unfreeze:
                    state["layer4"] = model.layer4.state_dict()
                    state["layer4_lr"] = head_lr / 10
                torch.save(state, path)
            if epoch == 1:
                writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(
                name,
                epoch,
                "val",
                round(row["val"], 4),
                "hour",
                round(row["hour"], 3),
                "within5",
                round(row["within5"], 3),
                flush=True,
            )
    return restore(model, path)


def train(device, data):
    torch.manual_seed(2140)
    torch.set_num_threads(4)
    for d in ("models", "results"):
        Path(d).mkdir(exist_ok=True)
    print("Training on", device, flush=True)
    model = ResNetClock().to(device)
    with np.load(data) as a:
        n, end = len(a["y"]) * 8 // 10, len(a["y"]) * 9 // 10
        y = torch.from_numpy(a["y"][:end]).to(device)
        z = cached(model, torch.from_numpy(a["x"][:end]), device)
    train_set, val_set = (z[:n], y[:n]), (z[n:], y[n:])
    train_stage(model, "resnet_frozen", train_set, val_set, unfreeze=False, epochs=18)
    # Begin the second stage at the minimum validation loss of the frozen run.
    train_stage(model, "resnet_last", train_set, val_set, unfreeze=True, epochs=12)
    del z, train_set, val_set
    splits = []
    for split in ("train", "val"):
        x, y = dataset(split)
        splits.append((cached(model, x, device), y.to(device)))
    for name, unfreeze in [("resnet_frozen", False), ("resnet_last", True)]:
        base = load_transfer(Path("models") / f"{name}.pt").to(device)
        train_stage(
            base, name + "_ft", *splits, unfreeze=unfreeze, epochs=12, photos=True
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        default="cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu",
    )
    parser.add_argument("--data", type=Path, default=Path("data/clocks.npz"))
    train(**vars(parser.parse_args()))
