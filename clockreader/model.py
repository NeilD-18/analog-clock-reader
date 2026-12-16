"""Trainable heads, clock geometry and shared decoding conventions."""

import math

import torch
import torch.nn.functional as F
from torch import nn


class ClockNet(nn.Module):
    def __init__(self, head, grid=1):
        super().__init__()
        if head not in ("class", "circle"):
            raise ValueError(head)
        self.head = head
        prev = 3
        layers = []
        for width in (32, 64, 128, 256):
            layers.extend(
                [
                    nn.Conv2d(prev, width, 3, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
            prev = width
        self.features = nn.Sequential(
            *layers, nn.AdaptiveAvgPool2d(grid), nn.Flatten(), nn.Dropout(0.3)
        )
        self.output = nn.Linear(256 * grid**2, 72 if head == "class" else 4)

    def forward(self, x):
        return self.output(self.features(x))


def targets(y):
    h, m = y.float().unbind(1)
    a, b = (60 * h + m) * (math.tau / 720), m * (math.tau / 60)
    return torch.stack([a.sin(), a.cos(), b.sin(), b.cos()], 1)


def loss(out, y):
    if out.shape[1] == 4:
        return F.mse_loss(out, targets(y))
    return F.cross_entropy(out[:, :12], y[:, 0]) + F.cross_entropy(out[:, 12:], y[:, 1])


def decode(out):
    if out.shape[1] == 72:
        return torch.stack([out[:, :12].argmax(1), out[:, 12:].argmax(1)], 1)
    hs, hc, ms, mc = out.unbind(1)
    minute = (torch.atan2(ms, mc) * (60 / math.tau)).round().long() % 60
    # Remove the elapsed fraction of an hour before rounding the hour hand.
    hour = (torch.atan2(hs, hc) * (12 / math.tau) - minute / 60).round().long() % 12
    return torch.stack([hour, minute], 1)


def metrics(pred, y):
    h = pred[:, 0] == y[:, 0]
    d = (pred[:, 1] - y[:, 1] + 30).remainder(60).sub(30).abs()
    return {
        k: v.float().mean().item()
        for k, v in {
            "hour": h,
            "within5": d <= 5,
            "minute": d == 0,
            "mae": d,
            "both": h & (d == 0),
        }.items()
    }


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = ClockNet(ck["head"], ck["grid"])
    model.load_state_dict(ck["weights"])
    return model.eval()


def preprocess(x):
    return x.permute(0, 3, 1, 2).float() / 127.5 - 1
