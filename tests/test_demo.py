from pathlib import Path

import pytest
import torch

from clockreader.demo import load_readers, read_crop
from clockreader.predict import ADAPTED, NAMES, image_array


def test_offline_demo_predictions(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path / "hub"))
    models = load_readers()
    assert set(models) == set(NAMES + ADAPTED)
    readings = read_crop(models, image_array("photos/332.png")[None])
    assert readings["polar_ft"] == "4:05"
    assert readings["polar"] == "4:04"
    assert readings["class1"] == "7:52"
    assert readings["circle1"] == "5:34"


def test_no_substitution_if_primary_checkpoint_missing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("models").mkdir()
    Path("models/polar.pt").touch()
    with pytest.raises(FileNotFoundError, match="polar_ft"):
        load_readers()


def test_gallery_uses_every_test_photo_and_drawing():
    import re

    from clockreader.demo import STATIC

    html = STATIC["/"].read_text()
    photo_paths = [f"/photos/{k}.png" for k in re.findall(r"\['(\d{3})',", html)]
    drawing_paths = re.findall(r"\['(examples/\w+\.png)',", html)
    assert len(photo_paths) == len(set(photo_paths)) == 40
    assert len(drawing_paths) == len(set(drawing_paths)) == 3
    expected = set(STATIC) - {"/"}
    assert set(photo_paths) | {"/" + k for k in drawing_paths} == expected
