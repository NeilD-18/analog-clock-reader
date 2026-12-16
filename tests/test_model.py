import torch

from clockreader.model import ClockNet, decode, loss, metrics, targets


def test_round_trip_all_times():
    y = torch.cartesian_prod(torch.arange(12), torch.arange(60))
    assert torch.equal(decode(targets(y)), y)


def test_wrap_and_boundary():
    y = torch.tensor([[11, 59], [0, 1], [3, 40]])
    p = torch.tensor([[0, 0], [0, 56], [3, 10]])
    scores = metrics(p, y)
    assert abs(scores["within5"] - 2 / 3) < 1e-6
    assert scores["mae"] == 12
    assert scores["both"] == 0


def test_heads_and_gradients():
    x = torch.zeros(2, 3, 128, 128)
    for head, width in (("circle", 4), ("class", 72)):
        net = ClockNet(head)
        out = net(x)
        assert out.shape == (2, width)
        loss(out, torch.tensor([[11, 59], [0, 0]])).backward()
        assert net.output.weight.grad.isfinite().all()
