from clockreader.render import angles, render


def test_hand_motion():
    assert angles(2, 30) == (75, 180)
    assert angles(12, 0) == (0, 0)
    assert angles(11, 59) == (359.5, 354)


def test_deterministic():
    x, y, _ = render(49)
    assert x.size == (128, 128)
    assert x.tobytes() == render(49)[0].tobytes()
    assert render(49, time=y)[1] == y
