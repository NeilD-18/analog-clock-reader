import torch

from clockreader.model import loss
from clockreader.resnet import ResNetClock, cached


def test_resnet_freeze_and_gradient():
    # No network or pretrained weights are needed for this architecture check.
    model = ResNetClock(pretrained=False)
    x = torch.rand(3, 3, 128, 128) * 2 - 1
    y = torch.tensor([[0, 0], [11, 59], [3, 45]])
    z = cached(model, x, "cpu")
    assert z.shape == (3, 256, 8, 8)
    assert all(not p.requires_grad for p in model.prefix.parameters())
    assert all(not p.requires_grad for p in model.layer4.parameters())
    assert not model.prefix.training and not model.layer4.training
    out = model.head(model.features(z))
    assert out.shape == (3, 72)
    torch.testing.assert_close(out, model(x))
    loss(out, y).backward()
    assert model.head.weight.grad is not None
    assert all(p.grad is None for p in model.layer4.parameters())
    model.configure(True)
    model.layer4.train()
    loss(model(x), y).backward()
    assert model.layer4[0].conv1.weight.grad is not None
    assert not model.prefix.training
    assert all(p.grad is None for p in model.prefix.parameters())


def test_resnet_checkpoints_and_results():
    import csv
    import json
    from pathlib import Path

    import numpy as np

    from clockreader.evaluate import photo_data, summarize
    from clockreader.predict import RESNET, RESNET_FT, format_time
    from clockreader.resnet import WEIGHTS

    _, truth, ids = photo_data()
    with open("results/resnet_photos.csv") as f:
        rows = list(csv.DictReader(f))
    assert [r["id"] for r in rows] == [r["id"] for r in ids]
    assert [r["actual"] for r in rows] == list(map(format_time, truth))
    scores = json.loads(Path("results/resnet_photos.json").read_text())
    for key in (*RESNET, *RESNET_FT):
        state = torch.load(f"models/{key}.pt", map_location="cpu", weights_only=True)
        assert state["weights"] == WEIGHTS.name
        with open(f"results/{key}.csv") as f:
            best = min(csv.DictReader(f), key=lambda r: float(r["val"]))
        assert state["epoch"] == int(best["epoch"])
        assert ("layer4" in state) == ("last" in key)
        if "last" in key:
            assert state["layer4_lr"] == state["head_lr"] / 10
        pred = np.array([list(map(int, r[key].split(":"))) for r in rows])
        pred[:, 0] %= 12
        means = summarize(pred, truth.numpy()).mean(0)
        expected = [
            scores[key][k] for k in ("hour", "within5", "minute", "mae", "both")
        ]
        np.testing.assert_allclose(means, expected, atol=1e-5)
