"""An extra reader that retains angle by unwrapping the face into radial samples."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def unwrap(x):
    """Convert centered NCHW crops in [-1,1] to 40 radius channels at 120 angles."""
    gray = x.mean(1)
    # Estimate the dial color from the central square. Both light and dark dials
    # then give positive hand contrast. Ignore low-contrast background texture.
    bg = gray[:, 36:92, 36:92].flatten(1).median(1).values[:, None, None]
    diff = (gray - bg).abs()
    scale = diff[:, 53:75, 53:75].flatten(1).amax(1).clamp_min(0.25)
    contrast = (diff / scale[:, None, None]).clamp(0, 1)
    # Find a likely pivot using the strongest local patch close to the image
    # center. This also works on solid hubs without a bright center pin.
    area = F.avg_pool2d(contrast[:, None, 54:74, 54:74], 7, stride=1)[:, 0]
    coords = torch.arange(57, 71, device=x.device, dtype=x.dtype)
    bias = (coords - 63.5) ** 2
    votes = (area - 0.0015 * (bias[:, None] + bias[None, :])).flatten(1)
    votes = (votes * 45).softmax(1).view(-1, 14, 14)
    cx = (votes.sum(1) @ coords)[:, None, None]
    cy = (votes.sum(2) @ coords)[:, None, None]
    a = torch.arange(120, device=x.device) * (math.tau / 120)
    r = torch.arange(6, 46, device=x.device)[:, None]
    grid = torch.stack([cx + r * a.sin(), cy - r * a.cos()], -1)
    return F.grid_sample(contrast[:, None], grid / 63.5 - 1, align_corners=True)[:, 0]


class PolarNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(40, 48, 5, padding=2, padding_mode="circular"),
            nn.BatchNorm1d(48),
            nn.ReLU(),
            nn.Conv1d(48, 32, 5, padding=2, padding_mode="circular"),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 2, 1),
        )

    def forward(self, spokes):
        return self.net(spokes)


def scores(out):
    """One log score per possible time, interpolating the moving hour hand."""
    t = torch.arange(720, device=out.device)
    left, frac = t // 6, (t % 6) / 6
    hour = (1 - frac) * out[:, 0, left] + frac * out[:, 0, (left + 1) % 120]
    return hour + out[:, 1, (t * 2) % 120]


def decode_polar(out):
    t = scores(out).argmax(1)
    return torch.stack((t // 60, t % 60), 1)


def train(epochs=15, seed=2140):
    import csv
    from pathlib import Path

    import numpy as np

    from .model import metrics, preprocess

    torch.set_num_threads(3)
    torch.manual_seed(seed)
    data = np.load("data/clocks.npz")
    y = torch.from_numpy(data["y"])
    n, end = len(y) * 8 // 10, len(y) * 9 // 10
    x = torch.cat(
        [unwrap(preprocess(b)) for b in torch.from_numpy(data["x"][:end]).split(128)]
    )
    model = PolarNet()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    best = float("inf")
    Path("results").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    with open("results/polar.csv", "w") as f:
        for epoch in range(1, epochs + 1):
            model.train()
            for ids in torch.randperm(n).split(128):
                z = x[ids]
                # Vary contrast and add weak sensor noise.
                z = (
                    z * (0.65 + 0.5 * torch.rand(len(z), 1, 1))
                    + 0.04 * torch.randn_like(z)
                ).clamp(0, 1)
                pred = model(z)
                target = y[ids]
                cost = F.cross_entropy(scores(pred), 60 * target[:, 0] + target[:, 1])
                opt.zero_grad(set_to_none=True)
                cost.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                out = model(x[n:])
                truth = y[n:end]
                val = F.cross_entropy(
                    scores(out), 60 * truth[:, 0] + truth[:, 1]
                ).item()
                row = dict(epoch=epoch, val=val, **metrics(decode_polar(out), truth))
            if val < best:
                best = val
                torch.save(
                    {
                        "head": "polar",
                        "epoch": epoch,
                        "seed": seed,
                        "weights": model.state_dict(),
                    },
                    "models/polar.pt",
                )
            if epoch == 1:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row, flush=True)


if __name__ == "__main__":
    train()
