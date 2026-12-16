import csv
from pathlib import Path

import pytest
import torch

from clockreader.evaluate import photo_data
from clockreader.finetune import dataset, objective
from clockreader.predict import ADAPTED, NAMES, format_time, predict, reader


def test_training_partitions():
    for split, size in [("train", 90), ("val", 30)]:
        x, y = dataset(split)
        assert x.shape == (size, 3, 128, 128)
        assert x.abs().max() <= 1
        assert y.shape == (size, 2)
        assert ((y >= 0) & (y < torch.tensor([12, 60]))).all()
    with pytest.raises(ValueError):
        dataset("test")


@torch.no_grad()
def test_released_adapted_checkpoints():
    xv, yv = dataset("val")
    x, y, ids = photo_data()
    with open("results/adapted.csv") as f:
        rows = list(csv.DictReader(f))
    assert [r["id"] for r in rows] == [r["id"] for r in ids]
    assert [r["actual"] for r in rows] == list(map(format_time, y))
    for name, adapted in zip(NAMES, ADAPTED):
        state = torch.load(
            Path("models") / f"{adapted}.pt", map_location="cpu", weights_only=True
        )
        assert state["base"] == name
        with open(f"results/{adapted}.csv") as f:
            history = list(csv.DictReader(f))
        best = min(history[1:], key=lambda row: float(row["val"]))
        assert int(best["epoch"]) == state["epoch"]
        model = reader(adapted)
        loss, _ = objective(model, xv, yv)
        assert loss.item() == pytest.approx(float(best["val"]), abs=1e-4)
        assert list(map(format_time, predict(model, x))) == [r[adapted] for r in rows]
