import torch

from clockreader.polar import PolarNet, decode_polar, unwrap
from clockreader.predict import format_time


def test_wraparound_decoding():
    a = torch.zeros((1, 2, 120))
    a[:, 0, 0] = 20
    a[:, 1, 118] = 20
    assert format_time(decode_polar(a)[0]) == "11:59"
    assert format_time([0, 1]) == "12:01"


def test_unwrap_and_circular_padding():
    x = torch.zeros(2, 3, 128, 128)
    x[0, :, 30:63, 62:66] = 1
    x[1, :, 62:66, 65:98] = -1
    s = unwrap(x)
    assert s.shape == (2, 40, 120)
    assert s[0, 15, 0] > 0.9
    assert s[1, 15, 30] > 0.9
    m = PolarNet().eval()
    assert torch.allclose(m(s.roll(19, -1)), m(s).roll(19, -1), atol=1e-5)
