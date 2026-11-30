"""Recordings in the real robot's format, and replaying them through the real-robot navigator."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/local"))
from go2_record import Recorder, Recording, ReplayGo2  # noqa: E402


def test_recording_round_trip(tmp_path):
    rec = Recorder(tmp_path / "r", source="test", body_height=0.3)
    for k in range(5):
        rec.state(100 + k * 0.1, k * 0.1, (k * 0.1, 0, 0.3), (0, 0, 0.1), truth=(k * 0.1, 0, 0, 0.1))
    rec.cloud(100.2, 0.25, [[1.0, 2.0, 0.5], [3.0, -1.0, 0.25]])
    rec.cloud(None, 0.35, np.zeros((0, 3)), frame="odom")
    rec.close()
    r = Recording(tmp_path / "r")
    assert r.meta["source"] == "test" and r.meta["states"] == 5 and r.meta["clouds"] == 2
    assert np.allclose(r.points(r.clouds[0]), [[1.0, 2.0, 0.5], [3.0, -1.0, 0.25]], atol=1e-3)
    assert r.points(r.clouds[1]).shape == (0, 3) and r.clouds[1]["frame"] == "odom"
    robot = ReplayGo2(r)
    assert robot.advance(0.15) and robot.read().position == (0.1, 0, 0.3) and robot.truth[0] == pytest.approx(0.1)
    assert robot.scan() is None                                  # no cloud yet
    robot.advance(0.3)
    pts, newest = robot.scan()
    assert newest == pytest.approx(0.25) and len(pts) == 2
    assert not robot.advance(10.0)                               # the recording has ended
    robot.move(1, 0, 0)
    assert robot.commands["move"] == 1


def test_simulated_recording_replays_with_an_unknown_start(tmp_path):
    mujoco = pytest.importorskip("mujoco")  # noqa: F841
    root = Path(__file__).resolve().parents[1]
    if not (root / "data/go2/multifloor/scene.xml").exists() or not (root / "data/go2/policy_moe_cts.npz").exists():
        pytest.skip("run prepare_multifloor_sim.py and export_go2_moe_policy.py first")
    import go2_multifloor_sim as sim
    from go2_record import replay
    from multifloor_map import Building

    request = {"start": {"floor": "F2", "position": [3.0, 6.0]}, "goal": {"floor": "F2", "position": [7.0, 6.5]}}
    # the obstacle guard of the simulated run would stop in front of the phantom: off, so that the replay meets it
    s = sim.run(request, tmp_path / "run", seconds=40, policy="moe", record=tmp_path / "rec", spin=6.0,
                phantoms=[(7.0, 5.0, 3.0, 0.4, 0.4, 0.9)], guard=False)
    assert s["status"] == "reached"
    meta = json.loads((tmp_path / "rec/meta.json").read_text())
    assert meta["truth"] and meta["clouds"] > 100 and meta["states"] > 1000
    building = Building.load(root / "data/go2/multifloor/building").for_policy("moe")
    out = replay(tmp_path / "rec", building, ("F2", None, None), ("F2", [7.0, 6.5]), tmp_path / "replay")
    assert out["start"]["ok"], out["start"]
    assert out["localization_error"]["max_m"] < 0.3 and out["localization_error"]["max_yaw_deg"] < 5
    assert out["obstacle_stop_steps"] > 0                        # the phantom on the way
    # first stop 0.5 m before the box (y 4.8 - 5.2); the simulated robot walks through it, so it goes on stopping
    assert all(abs(x - 7.0) < 0.5 and 4.0 < y < 5.3 for x, y, _ in out["obstacle_stops_at"])
    assert out["commands_sent"]["move"] == 0 and out["cloud_buffer"]["robot_clock"] > 0
    assert (tmp_path / "replay/replay.png").exists()
