"""Compute load for the web pages (system_load.py), on a fake /proc and /sys tree."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/local"))
from system_load import SystemLoad  # noqa: E402


def write(root, rel, text):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def stat(rows):
    # user nice system idle iowait irq softirq steal
    return "".join(f"{name} {busy} 0 0 {idle} 0 0 0 0 0 0\n" for name, busy, idle in rows) + "intr 1 2 3\n"


def jetson(tmp_path):
    write(tmp_path, "proc/stat", stat([("cpu", 100, 900), ("cpu0", 50, 450), ("cpu1", 50, 450)]))
    write(tmp_path, "proc/meminfo", "MemTotal:       16000000 kB\nMemFree:  1000 kB\nMemAvailable:   12000000 kB\n")
    write(tmp_path, "sys/devices/gpu.0/load", "345\n")
    write(tmp_path, "sys/class/thermal/thermal_zone0/type", "CPU-therm\n")
    write(tmp_path, "sys/class/thermal/thermal_zone0/temp", "54593\n")
    write(tmp_path, "sys/class/thermal/thermal_zone1/type", "broken\n")
    write(tmp_path, "sys/class/thermal/thermal_zone1/temp", "-273000\n")     # out of range: dropped
    return tmp_path


def test_cpu_per_core_memory_gpu_and_temperatures(tmp_path):
    root = jetson(tmp_path)
    t = [0.0]
    load = SystemLoad(root, clock=lambda: t[0])
    first = load.sample()
    assert first["cpu"] is None and first["cores"] is None          # needs two samples for a rate
    assert first["memory"] == {"used_mb": 3906, "total_mb": 15625, "percent": 25.0}
    assert first["gpu"] == [{"name": "GPU", "load": 34.5}]
    assert first["temperatures"] == {"CPU-therm": 54.6}
    # core 0 busy for 75 of the next 100 ticks, core 1 idle; total = the sum of both
    write(root, "proc/stat", stat([("cpu", 175, 1025), ("cpu0", 125, 475), ("cpu1", 50, 550)]))
    assert load.sample() is first                                    # cached within min_period
    t[0] = 1.0
    second = load.sample()
    assert second["cores"] == [75.0, 0.0] and second["cpu"] == 37.5 and second["ncores"] == 2


def test_missing_sources_are_none_not_errors(tmp_path):
    load = SystemLoad(tmp_path)
    s = load.sample()
    assert s["cpu"] is None and s["memory"] is None and s["gpu"] is None and s["temperatures"] == {}


def test_this_machine_can_be_sampled():
    s = SystemLoad().sample()
    assert s["memory"]["total_mb"] > 0 and s["host"]
