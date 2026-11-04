"""Request boundaries and lifecycle dispatch; physics validated by real rollouts."""

import pytest
from supernav.web.go2 import Go2Controller


def controller():
    c = Go2Controller.__new__(Go2Controller)
    c.layout = {"bounds": [[-12, -22], [11, 2]], "start": [-6.4, -0.13, -19.4]}
    return c


def test_robot_request_validation():
    c = controller()
    assert c.payload({"goal": [1, -20]}) == {"goal": [1, -20], "obstacles": []}
    for goal in (
        [True, 0],
        [0, float("nan")],
        [float("inf"), 0],
        [12, 0],
        ["1", 0],
        [1],
    ):
        with pytest.raises(ValueError):
            c.payload({"goal": goal})
    with pytest.raises(ValueError):
        c.payload({"goal": [1, -20], "obstacles": [{"center": [-6.4, -19.4]}]})
    with pytest.raises(ValueError):
        c.payload({"goal": [1, -20], "obstacles": [{}] * 5})
    # Unknown fields never become executable commands, paths, or arbitrary geometry.
    assert c.payload(
        {
            "goal": [1, -20],
            "command": "rm",
            "obstacles": [{"center": [-2, -19.7], "size": [100, 100]}],
        }
    )["obstacles"][0]["size"] == [0.4, 0.4]
