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
