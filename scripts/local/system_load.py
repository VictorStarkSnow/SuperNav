"""Compute load of the machine this runs on, for the web pages: CPU per core, memory, GPU, temperatures.

Only sources that need no root: /proc/stat, /proc/meminfo, /sys/class/thermal, the Jetson GPU load file
(/sys/devices/gpu.0/load, 0..1000) and, on a desktop / server GPU, `nvidia-smi` (cached). What cannot be read is
None (the page shows "—"). No dependencies; Python 3.8."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

JETSON_GPU = ("/sys/devices/gpu.0/load", "/sys/devices/platform/gpu.0/load", "/sys/devices/platform/17000000.ga10b/load")


class SystemLoad:
    def __init__(self, root="/", nvidia_period=2.0, clock=time.monotonic):
        self.root = Path(root)
        self.clock = clock
        self.lock = threading.Lock()
        self.prev = None                    # (total, idle) per cpu from the last sample
        self.last = None
        self.last_t = -1e9
        self.nvidia_period = nvidia_period
        self.nvidia = None
        self.nvidia_t = -1e9
        self.nvidia_cmd = shutil.which("nvidia-smi") if root == "/" else None
        self.gpu_file = next((self.root / p.lstrip("/") for p in JETSON_GPU
                              if os.access(self.root / p.lstrip("/"), os.R_OK)), None)

    # ------------------------------------------------------------------ sources
    def _cpu(self):
        """per-core and total busy % since the previous call (None the first time)"""
        rows = {}
        try:
            for line in (self.root / "proc/stat").read_text().splitlines():
                if not line.startswith("cpu"):
                    break
                name, *v = line.split()
                v = [int(x) for x in v[:8]]
                idle = v[3] + v[4]                              # idle + iowait
                rows[name] = (sum(v), idle)
        except (OSError, ValueError):
            return None, None
        prev, self.prev = self.prev, rows
        if prev is None:
            return None, None

        def busy(name):
            if name not in prev:
                return None
            dt, di = rows[name][0] - prev[name][0], rows[name][1] - prev[name][1]
            return None if dt <= 0 else round(100.0 * (dt - di) / dt, 1)

        cores = [busy(n) for n in sorted((n for n in rows if n != "cpu"), key=lambda n: int(n[3:]))]
        return busy("cpu"), cores

    def _memory(self):
        try:
            info = {}
            for line in (self.root / "proc/meminfo").read_text().splitlines():
                key, _, rest = line.partition(":")
                info[key] = int(rest.split()[0])                # kB
            total, avail = info["MemTotal"], info.get("MemAvailable", info.get("MemFree", 0))
            return {"used_mb": round((total - avail) / 1024), "total_mb": round(total / 1024),
                    "percent": round(100.0 * (total - avail) / total, 1)}
        except (OSError, ValueError, KeyError, ZeroDivisionError):
            return None

    def _temperatures(self):
        out = {}
        for zone in sorted((self.root / "sys/class/thermal").glob("thermal_zone*")):
            try:
                kind = (zone / "type").read_text().strip()
                milli = int((zone / "temp").read_text().strip())
            except (OSError, ValueError):
                continue
            if -40000 < milli < 150000:
                out[kind] = round(milli / 1000.0, 1)
        return out

    def _gpu(self, now):
        if self.gpu_file is not None:                           # Jetson: one integrated GPU
            try:
                return [{"name": "GPU", "load": round(int(self.gpu_file.read_text().strip()) / 10.0, 1)}]
            except (OSError, ValueError):
                return None
        if self.nvidia_cmd is None:
            return None
        if now - self.nvidia_t >= self.nvidia_period:
            self.nvidia_t = now
            try:
                text = subprocess.run([self.nvidia_cmd, "--query-gpu=index,name,utilization.gpu,temperature.gpu,"
                                       "memory.used,memory.total", "--format=csv,noheader,nounits"],
                                      capture_output=True, text=True, timeout=2.0).stdout
                gpus = []
                for line in text.strip().splitlines():
                    i, name, load, temp, used, total = [x.strip() for x in line.split(",")]
                    gpus.append({"name": f"GPU{i} {name}", "load": float(load), "temp": float(temp),
                                 "memory_mb": [int(used), int(total)]})
                self.nvidia = gpus or None
            except (OSError, ValueError, subprocess.SubprocessError):
                self.nvidia = None
        return self.nvidia

    # ------------------------------------------------------------------ the sample
    def sample(self, min_period=0.5):
        """the current load; samples at most every min_period seconds (CPU % is over that interval)"""
        with self.lock:
            now = self.clock()
            if self.last is not None and now - self.last_t < min_period:
                return self.last
            total, cores = self._cpu()
            try:
                load_avg = [round(v, 2) for v in os.getloadavg()] if self.root == Path("/") else None
            except OSError:
                load_avg = None
            self.last = {"host": socket.gethostname() if self.root == Path("/") else str(self.root),
                         "cpu": total, "cores": cores, "ncores": len(cores) if cores is not None else None,
                         "load_avg": load_avg, "memory": self._memory(), "gpu": self._gpu(now),
                         "temperatures": self._temperatures()}
            self.last_t = now
            return self.last
