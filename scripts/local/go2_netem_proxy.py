"""A bad link between the web page and the Go2, without root (tc netem needs it): a TCP / UDP proxy that adds
delay, a bandwidth cap, loss and outages.

    python scripts/local/go2_netem_proxy.py --listen 18792 --to 192.168.101.144:8792 --rtt 150 --loss 2 --kbps 2000
    python scripts/local/go2_netem_proxy.py --udp --listen 47111 --to 127.0.0.1:47110 --rtt 150 --loss 5

TCP is modelled, not emulated: the kernel TCP on both ends sees a clean loopback, so a "lost" segment is played as
what TCP does about it: the segment and everything after it on that connection (in-order delivery) arrive one
retransmission timeout late (RTO = max(200 ms, RTT + 200 ms), Linux' minimum and a typical variance). A lost SYN
delays a new connection by 1 s (the initial RTO), two lost by 3 s. An outage holds everything until it ends.
Bandwidth is shared by both directions of every connection, like one radio channel. At most a window of bytes
(64 KB + rate x RTT, a TCP window over the path) is in flight per direction: a sender faster than the link, or one
in an outage, blocks, as it would on the real link. UDP really loses datagrams.
Numbers from this model are estimates; confirm on the real link (tc netem on the dock, see docs/GO2_REMOTE_LINK).
"""

from __future__ import annotations

import argparse
import asyncio
import random
import socket
import time

MSS = 1400


class Link:
    """the shared link: delay, rate, loss, outages; times in seconds (monotonic)"""

    def __init__(self, rtt_ms=0.0, loss_pct=0.0, kbps=0.0, outages=(), seed=None, clock=time.monotonic):
        self.one_way = rtt_ms / 2000
        self.rtt = rtt_ms / 1000
        self.loss = loss_pct / 100
        self.rate = kbps * 1000 / 8 if kbps > 0 else 0.0          # bytes per second
        self.clock = clock
        self.t0 = clock()
        self.outages = [(self.t0 + s, self.t0 + s + d) for s, d in outages]
        self.free_at = 0.0                                          # when the channel is free again
        self.rng = random.Random(seed)
        self.stats = {"bytes": 0, "segments": 0, "lost": 0, "syn_lost": 0}

    def window(self):
        """bytes in flight per direction before the sender blocks"""
        return 65536 + int((self.rate or 2.5e6) * self.rtt)

    def rto(self):
        return max(0.2, self.rtt + 0.2)

    def after_outage(self, t):
        for start, end in self.outages:
            if start <= t < end:
                return end
        return t

    def departure(self, size, now):
        """when a segment of `size` bytes handed over now leaves the far end"""
        start = max(now, self.free_at)
        send = size / self.rate if self.rate else 0.0
        self.free_at = start + send
        t = self.after_outage(start + send) + self.one_way
        self.stats["bytes"] += size
        self.stats["segments"] += 1
        if self.rng.random() < self.loss:
            self.stats["lost"] += 1
            t = self.after_outage(t + self.rto())
        return t

    def connect_delay(self):
        d = 0.0
        if self.rng.random() < self.loss:
            self.stats["syn_lost"] += 1
            d = 1.0 if self.rng.random() >= self.loss else 3.0
        now = self.clock()
        return self.after_outage(now + d + self.rtt) - now

    def udp_fate(self, now):
        """-> seconds until delivery, or None (lost)"""
        if self.rng.random() < self.loss:
            return None
        start = max(now, self.free_at)
        for s, e in self.outages:
            if s <= start < e:
                return None
        return start - now + self.one_way


async def pipe(link: Link, reader, writer):
    """one direction of a connection: in order, every segment at its departure time (never earlier than the last)"""
    queue: asyncio.Queue = asyncio.Queue()
    inflight = [0]
    room = asyncio.Event()
    room.set()

    async def deliver():
        last = 0.0
        while True:
            item = await queue.get()
            if item is None:
                break
            t, data = item
            last = max(last, t)                  # in-order: a late segment holds the ones behind it
            wait = last - link.clock()
            if wait > 0:
                await asyncio.sleep(wait)
            writer.write(data)
            await writer.drain()
            inflight[0] -= len(data)
            if inflight[0] < link.window():
                room.set()
        writer.close()

    task = asyncio.create_task(deliver())
    try:
        while True:
            data = await reader.read(65536)
            if not data:
                break
            for i in range(0, len(data), MSS):
                while inflight[0] >= link.window():       # the window is full: the sender waits for acks
                    room.clear()
                    await room.wait()
                seg = data[i:i + MSS]
                inflight[0] += len(seg)
                await queue.put((link.departure(len(seg), link.clock()), seg))
    except (ConnectionResetError, BrokenPipeError):
        pass
    await queue.put(None)
    try:
        await task
    except (ConnectionResetError, BrokenPipeError):
        pass


async def tcp_proxy(link: Link, listen_host, listen_port, host, port):
    async def handle(cr, cw):
        await asyncio.sleep(link.connect_delay())
        try:
            # a small receive buffer towards the far end: the window, not this computer's memory, holds the
            # backlog, so a sender faster than the link feels it (as it would through a real bottleneck)
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
            sock.setblocking(False)
            await asyncio.get_running_loop().sock_connect(sock, (host, port))
            sr, sw = await asyncio.open_connection(sock=sock)
        except OSError:
            cw.close()
            return
        await asyncio.gather(pipe(link, cr, sw), pipe(link, sr, cw), return_exceptions=True)

    server = await asyncio.start_server(handle, listen_host, listen_port)
    async with server:
        await server.serve_forever()


class UdpRelay(asyncio.DatagramProtocol):
    def __init__(self, link, target):
        self.link, self.target, self.client, self.out = link, target, None, None

    def connection_made(self, transport):
        self.transport = transport

    def datagram_received(self, data, addr):
        loop = asyncio.get_running_loop()
        if addr == self.target:                  # reply: back to the last client
            dest, via = self.client, self.transport
        else:
            self.client, dest, via = addr, self.target, self.transport
        if dest is None:
            return
        delay = self.link.udp_fate(self.link.clock())
        if delay is not None:
            loop.call_later(delay, via.sendto, data, dest)


async def udp_proxy(link, listen_host, listen_port, host, port):
    loop = asyncio.get_running_loop()
    target = (host, port)
    await loop.create_datagram_endpoint(lambda: UdpRelay(link, target), local_addr=(listen_host, listen_port))
    await asyncio.Event().wait()


def parse_outages(items):
    out = []
    for item in items or []:
        start, dur = item.split(":")
        out.append((float(start), float(dur)))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--listen", type=int, required=True)
    p.add_argument("--listen-host", default="127.0.0.1")
    p.add_argument("--to", required=True, help="HOST:PORT")
    p.add_argument("--rtt", type=float, default=0.0, help="added round-trip time (ms)")
    p.add_argument("--loss", type=float, default=0.0, help="segment / datagram loss (%%)")
    p.add_argument("--kbps", type=float, default=0.0, help="bandwidth cap (kbit/s, both directions together)")
    p.add_argument("--outage", action="append", help="START:SECONDS after start-up, nothing gets through (repeat)")
    p.add_argument("--udp", action="store_true")
    p.add_argument("--seed", type=int)
    a = p.parse_args()
    host, port = a.to.rsplit(":", 1)
    link = Link(a.rtt, a.loss, a.kbps, parse_outages(a.outage), a.seed)
    run = udp_proxy if a.udp else tcp_proxy
    try:
        asyncio.run(run(link, a.listen_host, a.listen, host, int(port)))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
