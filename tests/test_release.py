"""Check that a clean checkout reproduces all published photo readings."""

import csv
import json
from pathlib import Path

import pytest
import torch

from clockreader.evaluate import photo_data
from clockreader.model import metrics
from clockreader.predict import NAMES, format_time, predict, reader


@pytest.mark.parametrize("name", NAMES)
def test_release(name):
    with open(f"results/{name}.csv") as f:
        chosen = min(csv.DictReader(f), key=lambda r: float(r["val"]))
    checkpoint = torch.load(f"models/{name}.pt", map_location="cpu", weights_only=True)
    assert checkpoint["epoch"] == int(chosen["epoch"])
    x, labels, ids = photo_data()
    predictions = predict(reader(name), x)
    with open("results/photos.csv") as f:
        outputs = list(csv.DictReader(f))
    assert [r["id"] for r in outputs] == [r["id"] for r in ids]
    assert [r[name] for r in outputs] == [format_time(p) for p in predictions]
    expected = json.loads(Path("results/photos.json").read_text())[name]
    for metric, value in metrics(predictions, labels).items():
        assert expected[metric] == pytest.approx(value)
