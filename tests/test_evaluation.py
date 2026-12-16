import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from clockreader.diagnostics import perturb
from clockreader.evaluate import interval, photo_data, summarize
from clockreader.model import metrics
from clockreader.predict import image_array, predict, reader


def test_test_set_is_frozen():
    x, y, rows = photo_data()
    assert len(rows) == len({r["id"] for r in rows}) == 40
    assert x.shape == (40, 128, 128, 3) and x.dtype == np.uint8
    assert ((0 <= y) & (y < torch.tensor([12, 60]))).all()
    with open("photos/manifest.csv", encoding="utf8") as f:
        for r in csv.DictReader(f):
            digest = hashlib.sha256(
                (Path("photos") / r["file"]).read_bytes()
            ).hexdigest()
            assert digest == r["sha256"]
            assert r["source"].startswith("https://commons.wikimedia.org/wiki/File:")
            assert r["author"] and r["license"]


def test_paired_scores():
    y = np.array([[0, 59], [1, 2], [5, 5]])
    pred = np.array([[0, 0], [1, 8], [5, 5]])
    v = summarize(pred, y)
    actual = metrics(torch.tensor(pred), torch.tensor(y))
    assert np.allclose(v.mean(0), list(actual.values()))
    assert interval(v - v)["mae"] == [0.0, 0.0]


def test_interventions():
    x = np.stack([image_array("examples/roman.png")])
    clean = x.copy()
    assert np.array_equal(perturb(x, "offset")[:, :, 8:], clean[:, :, :-8])
    for condition in ("tilt", "seconds"):
        assert not np.array_equal(perturb(x, condition), clean)
    assert np.array_equal(x, clean)


def test_polar_release():
    x = np.stack(
        [image_array("examples/half_past.png"), image_array("examples/overlap.png")]
    )
    assert predict(reader("polar"), x).tolist() == [[2, 30], [0, 0]]
