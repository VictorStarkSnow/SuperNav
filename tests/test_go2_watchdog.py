"""The watchdog of the real-Go2 navigator: its decision, the UDP heartbeat, and the navigator's side."""

import socket
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/local"))
from go2_watchdog import Heartbeat, Watchdog, parse_address, serve  # noqa: E402


class Stops:
    def __init__(self):
        self.n = 0

    def __call__(self):
        self.n += 1


def test_silence_while_armed_stops_the_robot_and_latches():
    stops = Stops()
    w = Watchdog(stops, timeout=0.5, hold_s=1.0, period=0.1, log=lambda m: None)
    for k in range(10):                                      # 20 Hz heartbeats, armed
        assert w.beat({"session": "a", "seq": k, "armed": True}, k * 0.05)["tripped"] == ""
        w.tick(k * 0.05)
    assert stops.n == 0
    for k in range(10, 50):                                  # the navigator hangs at t = 0.45
        w.tick(k * 0.05)
    assert w.tripped and 8 <= stops.n <= 12                  # StopMove at 10 Hz for the hold time, then quiet
    reply = w.beat({"session": "a", "seq": 99, "armed": True}, 2.6)
    assert reply["tripped"]                                  # the navigator is told, and stays stopped
    assert w.beat({"session": "b", "seq": 1, "armed": False}, 2.7)["tripped"] == ""   # a new run clears it


@pytest.mark.parametrize("last", [{"armed": False}, {"armed": True, "bye": True}])
def test_silence_when_not_armed_or_after_a_clean_exit_is_fine(last):
    stops = Stops()
    w = Watchdog(stops, timeout=0.5, log=lambda m: None)
    w.beat({"session": "a", "seq": 1, **last}, 0.0)
    for k in range(100):
        w.tick(k * 0.05)
    assert stops.n == 0 and not w.tripped


def test_a_failing_stopmove_is_retried():
    calls = []

    def stop():
        calls.append(1)
        raise RuntimeError("dds")

    w = Watchdog(stop, timeout=0.2, hold_s=0.5, period=0.1, log=lambda m: None)
    w.beat({"session": "a", "seq": 1, "armed": True}, 0.0)
    for k in range(30):
        w.tick(k * 0.05)
    assert len(calls) >= 4


def test_heartbeat_over_udp():
    """the real sockets: answered heartbeats are fine; a navigator that stops beating is stopped and told so"""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    stops = Stops()
    w = Watchdog(stops, timeout=0.3, hold_s=0.5, log=lambda m: None)
    thread = threading.Thread(target=serve, args=(w, sock), kwargs={"until": time.monotonic() + 3.0}, daemon=True)
    thread.start()
    hb = Heartbeat(("127.0.0.1", port), timeout=0.3)
    assert hb.handshake(wait=1.0) == ""
    for _ in range(6):
        hb.beat(True, True)
        time.sleep(0.05)
        assert hb.problem(time.monotonic()) == ""
    time.sleep(0.8)                                          # the navigator is stuck
    assert stops.n >= 1 and w.tripped
    assert "无响应" in hb.problem(time.monotonic())          # its own check: the last answered beat is old
    hb.beat(True, True)
    time.sleep(0.1)
    assert "看门狗已停机" in hb.problem(time.monotonic())
    hb.close()
    thread.join(timeout=4.0)
    sock.close()


def test_no_watchdog_running_is_a_problem():
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()                                            # nothing listens there now
    hb = Heartbeat(("127.0.0.1", port), timeout=0.3)
    assert "无响应" in hb.handshake(wait=0.4)


def test_parse_address():
    assert parse_address("10.0.0.2:5000") == ("10.0.0.2", 5000)
    assert parse_address(":5000") == ("127.0.0.1", 5000)


# ------------------------------------------------------------------------------------------- navigator side
class FakeHeartbeat:
    def __init__(self):
        self.why = ""
        self.beats = []

    def problem(self, now):
        return self.why

    def beat(self, armed, moving=False):
        self.beats.append((armed, moving))


def test_the_navigator_disarms_when_the_watchdog_has_a_problem():
    pytest.importorskip("scipy")
    from test_go2_multifloor_real import make

    hb = FakeHeartbeat()
    nav, robot, gate = make(watchdog=hb)
    for _ in range(20):
        nav.step()
        robot.advance(0.05, nav)
    assert robot.moves > 0 and hb.beats[-1] == (True, True)  # walking, and says so
    hb.why = "看门狗无响应"
    out = nav.step()
    assert out["sent"] == [0.0, 0.0, 0.0] and not gate.armed and "看门狗" in gate.tripped
    assert robot.stops == 1 and hb.beats[-1] == (False, False)
    hb.why = ""
    nav.step()                                               # latched: needs a new ARM
    assert not gate.armed


class FlakySocket:
    """a UDP socket stand-in: recvfrom raises OSError now and then (an ICMP error from an earlier answer), sendto
    fails once; `closed` makes every call fail as on a closed socket"""

    def __init__(self, script):
        self.script = list(script)
        self.sent = 0
        self.closed = False

    def settimeout(self, t):
        pass

    def fileno(self):
        return -1 if self.closed else 3

    def recvfrom(self, n):
        if self.closed:
            raise OSError(9, "Bad file descriptor")
        if not self.script:
            raise socket.timeout()
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        if item == "close":
            self.closed = True
            raise OSError(9, "Bad file descriptor")
        return item, ("127.0.0.1", 9)

    def sendto(self, data, addr):
        self.sent += 1
        if self.sent == 1:
            raise OSError(111, "Connection refused")


def test_socket_errors_do_not_end_the_watchdog_and_an_exit_while_armed_stops():
    import json

    stops = Stops()
    w = Watchdog(stops, timeout=10.0, log=lambda m: None)
    beat = lambda k: json.dumps({"session": "a", "seq": k, "armed": True}).encode()  # noqa: E731
    sock = FlakySocket([beat(1), ConnectionRefusedError(111, "refused"), beat(2), OSError(105, "ENOBUFS"), beat(3)])
    t = [0.0]

    def clock():
        t[0] += 0.01
        return t[0]
    serve(w, sock, clock=clock, until=0.5)
    assert sock.sent == 3 and w.armed                         # all three answered (one sendto failed), still serving
    assert stops.n >= 1                                       # left while armed: StopMove on the way out
    stops.n = 0
    w2 = Watchdog(stops, timeout=10.0, log=lambda m: None)
    serve(w2, FlakySocket([beat(1), "close"]), clock=clock)   # the socket goes away: the loop ends, with a stop
    assert w2.armed and stops.n == 1


def test_a_clean_exit_when_not_armed_sends_nothing():
    stops = Stops()
    w = Watchdog(stops, timeout=10.0, log=lambda m: None)
    t = [0.0]

    def clock():
        t[0] += 0.01
        return t[0]
    serve(w, FlakySocket([b'{"session": "a", "seq": 1, "armed": false}']), clock=clock, until=0.3)
    assert stops.n == 0
