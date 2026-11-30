"""A watchdog for go2_multifloor_real.py, in a process of its own. NOT YET VERIFIED ON A ROBOT.

SportClient.Move is a call without a reply: how long the Go2 keeps walking after the commands stop coming is up to
its firmware (not measured). If the navigator crashes, hangs (a long computation, a stuck DDS call) or loses its
network link while the robot walks, nothing tells the robot to stop. This process does: the navigator sends it a
heartbeat every control step (UDP, 20 Hz); while the navigator says it is armed and the heartbeats stop for longer
than --timeout, the watchdog sends StopMove (the robot keeps standing; never Damp) a few times a second for
--hold seconds, and latches: every later heartbeat of that navigator run is answered with the reason, and the
navigator disarms. Only a new navigator run (a new session) clears it.

The navigator also checks the watchdog: each step it needs an answer to a heartbeat it sent less than its own
timeout ago. A late answer means either the watchdog is gone or the navigator itself was stuck; both disarm.

    python scripts/local/go2_watchdog.py --iface eth0                  # same computer as the navigator
    python scripts/local/go2_watchdog.py --iface eth0 --bind 0.0.0.0   # on the robot's dock, navigator elsewhere:
                                                                        # then a lost network link stops it too
    python scripts/local/go2_watchdog.py --dry-run                     # no SDK: prints instead of StopMove

What it does not cover: the watchdog process itself dying together with the computer it runs on (run it on the
robot's dock if the navigator runs on a laptop), and the time the robot takes to stop once StopMove arrives.
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import sys
import time
import uuid
from pathlib import Path

PORT = 47110


# ============================================================================================ watchdog side
class Watchdog:
    """The decision, without sockets or SDK: beat() for every heartbeat, tick() as often as possible."""

    def __init__(self, stop, timeout=0.5, hold_s=2.0, period=0.1, log=print):
        self.stop, self.timeout, self.hold_s, self.period, self.log = stop, timeout, hold_s, period, log
        self.session = None
        self.last = -math.inf
        self.armed = False
        self.tripped = ""
        self.stopping_until = -math.inf
        self.last_stop = -math.inf
        self.stops = 0

    def beat(self, msg: dict, now: float) -> dict:
        session = str(msg.get("session", ""))
        if session != self.session:
            if self.session is not None:
                self.log(f"新的导航会话 {session}（上一个 {self.session}{'，曾触发：' + self.tripped if self.tripped else ''}）")
            self.session, self.tripped, self.stopping_until = session, "", -math.inf
        self.last = now
        self.armed = bool(msg.get("armed")) and not msg.get("bye")
        return {"session": session, "seq": msg.get("seq"), "tripped": self.tripped}

    def tick(self, now: float):
        if self.armed and not self.tripped and now - self.last > self.timeout:
            self.tripped = f"导航程序 {now - self.last:.2f} 秒没有心跳"
            self.stopping_until = now + self.hold_s
            self.log(f"触发：{self.tripped}，发送 StopMove")
        if now < self.stopping_until and now - self.last_stop >= self.period:
            self.last_stop = now
            self.stops += 1
            try:
                self.stop()
            except Exception as exc:                    # keep trying for the whole hold time
                self.log(f"StopMove 失败：{exc}")

    def last_stop_on_exit(self, now: float, tries=3):
        """the watchdog is going away: if a navigator is armed (or a trip is still being held), StopMove now, at
        most `tries` calls (each bounded by the SDK client's timeout). -> True if it sent any."""
        if not (self.armed or now < self.stopping_until):
            return False
        self.log("看门狗退出时导航仍处于 ARM（或正在停机）：发送 StopMove")
        for _ in range(tries):
            self.stops += 1
            try:
                code = self.stop()
            except Exception as exc:
                self.log(f"StopMove 失败：{exc}")
                continue
            if code in (0, None):
                break
            self.log(f"StopMove 返回 {code}")
        return True


def serve(watchdog: Watchdog, sock: socket.socket, clock=time.monotonic, until=None):
    """answer heartbeats and tick until `until` (or forever). A socket error (an ICMP "port unreachable" left by an
    answer to a navigator that has gone, a full buffer) is skipped, never the end of the watchdog; whenever the loop
    ends (closed socket, Ctrl-C, any exception) while a navigator is armed, StopMove is sent first."""
    sock.settimeout(0.02)
    try:
        while until is None or clock() < until:
            try:
                data, addr = sock.recvfrom(4096)
            except socket.timeout:
                data = None
            except OSError as exc:
                if sock.fileno() < 0:                   # closed: nothing more will arrive
                    watchdog.log(f"看门狗套接字已关闭：{exc}")
                    break
                data = None
                time.sleep(0.005)                       # no busy loop on a persistent error
            now = clock()
            if data:
                try:
                    msg = json.loads(data)
                except ValueError:
                    msg = None
                if isinstance(msg, dict):
                    reply = json.dumps(watchdog.beat(msg, now), ensure_ascii=False).encode()
                    try:
                        sock.sendto(reply, addr)
                    except OSError:                     # the navigator sees no answer and disarms by itself
                        pass
            watchdog.tick(now)
    finally:
        watchdog.last_stop_on_exit(clock())


# ============================================================================================ navigator side
class Heartbeat:
    """The navigator's end. beat() every step; problem(now) -> "" while the watchdog answers in time."""

    def __init__(self, address=("127.0.0.1", PORT), timeout=0.5, clock=time.monotonic):
        self.address, self.timeout, self.clock = address, timeout, clock
        self.session = uuid.uuid4().hex[:8]
        self.seq = 0
        self.sent = {}                                  # seq -> when it was sent
        self.answered = -math.inf                       # when the newest answered heartbeat was sent
        self.tripped = ""
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)

    def beat(self, armed, moving=False, bye=False):
        self.seq += 1
        self.sent[self.seq] = self.clock()
        for old in [s for s in self.sent if s < self.seq - 200]:
            del self.sent[old]
        msg = {"session": self.session, "seq": self.seq, "armed": bool(armed), "moving": bool(moving), "bye": bye}
        try:
            self.sock.sendto(json.dumps(msg).encode(), self.address)
        except OSError:
            pass                                        # no route: shows up as no answer

    def poll(self):
        while True:
            try:
                data = self.sock.recv(4096)
            except (BlockingIOError, InterruptedError):
                return
            except OSError:                             # e.g. ICMP port unreachable: no watchdog there
                return
            try:
                msg = json.loads(data)
            except ValueError:
                continue
            if msg.get("session") != self.session:
                continue
            sent = self.sent.get(msg.get("seq"))
            if sent is not None:
                self.answered = max(self.answered, sent)
            if msg.get("tripped"):
                self.tripped = msg["tripped"]

    def problem(self, now):
        self.poll()
        if self.tripped:
            return f"看门狗已停机：{self.tripped}"
        if now - self.answered > self.timeout:
            return "看门狗无响应（看门狗未运行，或导航程序卡住了）"
        return ""

    def handshake(self, wait=3.0):
        """before arming: beat until the watchdog answers; -> "" or the problem"""
        end = self.clock() + wait
        while self.clock() < end:
            self.beat(False)
            time.sleep(0.05)
            if not self.problem(self.clock()):
                return ""
        return self.problem(self.clock())

    def close(self):
        self.beat(False, bye=True)
        self.sock.close()


def parse_address(text, default_host="127.0.0.1"):
    host, _, port = text.rpartition(":")
    return (host or default_host, int(port))


# ============================================================================================ command line
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--iface", help="network interface wired to the Go2 (not needed with --dry-run)")
    p.add_argument("--bind", default="127.0.0.1", help="address to listen on (0.0.0.0: navigator on another computer)")
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--timeout", type=float, default=0.5, help="seconds without a heartbeat before stopping the robot")
    p.add_argument("--hold", type=float, default=2.0, help="keep sending StopMove this long after tripping")
    p.add_argument("--dry-run", action="store_true", help="print instead of sending StopMove")
    a = p.parse_args()
    if a.dry_run:
        stop = lambda: print(time.strftime("%H:%M:%S"), "（演练）StopMove", flush=True)  # noqa: E731
    else:
        if not a.iface:
            p.error("--iface is required unless --dry-run")
        root = Path(__file__).resolve().parents[2]
        sdk = root / "third_party/unitree_sdk2_python"
        if sdk.is_dir():
            sys.path.insert(0, str(sdk))
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        from unitree_sdk2py.go2.sport.sport_client import SportClient

        ChannelFactoryInitialize(0, a.iface)
        sport = SportClient()
        sport.SetTimeout(1.0)
        sport.Init()
        stop = sport.StopMove
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((a.bind, a.port))
    stamp = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)  # noqa: E731
    stamp(f"看门狗已启动：{a.bind}:{a.port}，超时 {a.timeout} s。Ctrl-C 结束。")
    try:
        serve(Watchdog(stop, a.timeout, a.hold, log=stamp), sock)
    except KeyboardInterrupt:
        stamp("看门狗退出")


if __name__ == "__main__":
    main()
