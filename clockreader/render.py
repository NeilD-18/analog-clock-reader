"""Deterministic, two-hand analog clocks. No input photographs required."""

import argparse
import math
from functools import lru_cache
from pathlib import Path
from random import Random

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROMAN = ["XII", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI"]
PAPER = ["#f6f1e4", "#ffffff", "#dee5e8", "#e1d7be", "#e3ece4"]
INK = ["#17191d", "#10233d", "#331914", "#272727"]


def angles(h, m):
    return 30 * (h % 12) + 0.5 * m, 6 * m


@lru_cache(None)
def font(serif, size):
    from matplotlib import get_data_path

    face = "DejaVuSerif" if serif else "DejaVuSans"
    return ImageFont.truetype(
        str(Path(get_data_path()) / f"fonts/ttf/{face}.ttf"), size
    )


def render(seed, time=None, rotation=None, style=None):
    r = Random(int(seed))
    h, m = time or (r.randrange(12), r.randrange(60))
    dial = style or r.choice(["arabic", "roman", "ticks"])
    # Most photographs are approximately upright, with a smaller tail of tilted faces.
    tilt = r.uniform(-20, 20) if r.random() < 0.2 else r.uniform(-3, 3)
    if rotation is not None:
        tilt = rotation
    size = 384
    cx, cy = (size / 2 + r.uniform(-12, 12) for _ in range(2))
    radius = r.uniform(149, 176)
    face, hand = r.choice(PAPER), r.choice(INK)
    if r.random() < 0.18:
        face, hand = hand, face
    bg = tuple(r.randint(75, 245) for _ in range(3))
    if r.random() < 0.5:
        noise = np.random.default_rng(seed).normal(0, 22, (24, 24, 1))
        im = Image.fromarray(np.clip(bg + noise, 0, 255).astype("uint8")).resize(
            (size, size)
        )
    else:
        im = Image.new("RGB", (size, size), bg)
    d = ImageDraw.Draw(im)

    def point(deg, length):
        a = math.radians(deg + tilt)
        return cx + radius * length * math.sin(a), cy - radius * length * math.cos(a)

    d.circle((cx, cy), radius + r.randint(4, 14), r.choice(INK + ["#ac9f8b"]))
    d.circle((cx, cy), radius, face)
    for k in range(60):
        major = k % 5 == 0
        d.line(
            [point(k * 6, 0.88 if major else 0.93), point(k * 6, 0.97)],
            hand,
            4 if major else 2,
        )
    if dial != "ticks":
        f = font(dial == "roman", round(radius * (0.117 if dial == "roman" else 0.16)))
        for k in range(12):
            label = ROMAN[k] if dial == "roman" else str(k or 12)
            d.text(point(k * 30, 0.75), label, fill=hand, font=f, anchor="mm")
    else:
        d.line([point(0, 0.78), point(0, 0.97)], hand, 7)
    ah, am = angles(h, m)
    w = r.randint(5, 8)
    d.line([point(ah, -0.065), point(ah, r.uniform(0.45, 0.57))], hand, w + 5)
    d.line([point(am, -0.1), point(am, r.uniform(0.73, 0.87))], hand, w)
    d.circle((cx, cy), 10, hand)
    d.circle((cx, cy), 4, face)
    return im.resize((128, 128), Image.Resampling.LANCZOS), (h % 12, m), (dial, tilt)


def sample(i):
    im, y, meta = render(i)
    return np.asarray(im), y, meta


def generate(count, seed, output, workers):
    n = count
    from multiprocessing import get_context

    seeds = np.random.default_rng(seed).permutation(n) + seed * 100000
    x = np.empty((n, 128, 128, 3), dtype="uint8")
    y = np.empty((n, 2), dtype="int64")
    styles, tilts = [], []
    with get_context("spawn").Pool(workers) as pool:
        for j, (img, label, (dial, tilt)) in enumerate(
            pool.imap(sample, seeds, chunksize=32)
        ):
            x[j], y[j] = img, label
            styles.append(dial)
            tilts.append(tilt)
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez(output, x=x, y=y, style=styles, tilt=tilts, seed=seeds)
    print(f"Saved {n} clocks to {output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=10000)
    p.add_argument("--seed", type=int, default=2140)
    p.add_argument("--output", type=Path, default=Path("data/clocks.npz"))
    p.add_argument("--workers", type=int, default=4)
    generate(**vars(p.parse_args()))
