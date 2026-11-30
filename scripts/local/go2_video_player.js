// The Go2 front camera, H.264 in fMP4 from go2_video_stream.py, played through Media Source Extensions.
//   const player = Go2Video.attach(videoElement, "http://<dock>:8793", status => ...);   // null: no MSE here
//   player.stop();                       // nothing is fetched (and the dock encodes nothing) while stopped
//   player.start();
//   player.info                          // {kbps, fps, lag_ms, drops, connected}
// Always at the live edge: whatever is buffered beyond maxLag is skipped, never played late. Pictures that arrive
// later and later (a buffer in the network filling up) are reported to the dock, which lowers the bitrate; past
// resyncMs the player drops the connection and everything queued in it, and starts again at a fresh keyframe.
(function () {
  "use strict";
  const MS = window.ManagedMediaSource || window.MediaSource;

  function concat(a, b) { const c = new Uint8Array(a.length + b.length); c.set(a); c.set(b, a.length); return c; }
  function u32(d, i) { return ((d[i] << 24) | (d[i + 1] << 16) | (d[i + 2] << 8) | d[i + 3]) >>> 0; }
  function type(d, i) { return String.fromCharCode(d[i + 4], d[i + 5], d[i + 6], d[i + 7]); }

  // the codec of an init segment (ftyp + moov): avc1.PPCCLL from the avcC box
  function codecOf(init) {
    for (let i = 0; i + 12 < init.length; i++) {
      if (init[i] === 0x61 && init[i + 1] === 0x76 && init[i + 2] === 0x63 && init[i + 3] === 0x43) {   // "avcC"
        const h = x => x.toString(16).padStart(2, "0");
        return "avc1." + h(init[i + 5]) + h(init[i + 6]) + h(init[i + 7]);
      }
    }
    return "avc1.42e01f";
  }

  // the decode time (seconds) of a fragment, from the tfdt box in its moof
  function decodeTime(d, from, to) {
    for (let i = from; i + 20 <= to; i++) {
      if (d[i] === 0x74 && d[i + 1] === 0x66 && d[i + 2] === 0x64 && d[i + 3] === 0x74) {   // "tfdt"
        const v1 = d[i + 4] === 1, j = i + 8;
        const t = v1 ? u32(d, j) * 4294967296 + u32(d, j + 4) : u32(d, j);
        return t / 90000;
      }
    }
    return null;
  }

  function attach(video, base, onStatus, options) {
    if (!MS) return null;
    const opt = Object.assign({ maxLag: 0.5, keep: 8, resyncMs: 1500, resyncHoldMs: 2000 }, options || {});
    const id = Math.random().toString(36).slice(2, 10);
    // drift: the smallest lateness of the last second (a lost packet delays one picture; a filling buffer all)
    let baseline = Infinity, drift = 0, windowMin = Infinity, driftHigh = null, lastReport = 0;
    const say = onStatus || (() => {});
    let running = false, abort = null, ms = null, sb = null, queue = [], timer = null, retry = null;
    const info = { kbps: 0, fps: 0, lag_ms: null, drift_ms: 0, drops: 0, resyncs: 0, connected: false };
    let bytes = [], frames = [];

    function pump() {
      if (!sb || sb.updating || !queue.length) return;
      try { sb.appendBuffer(queue.shift()); }
      catch (e) {                       // QuotaExceeded or a decode error: start over at the next keyframe
        queue = []; restart("append " + e.name);
      }
    }

    function tick() {
      const now = performance.now();
      bytes = bytes.filter(b => now - b[0] < 3000); frames = frames.filter(t => now - t < 3000);
      info.kbps = Math.round(bytes.reduce((s, b) => s + b[1], 0) * 8 / 3000);
      info.fps = +(frames.length / 3).toFixed(1);
      if (sb && video.buffered.length) {
        const end = video.buffered.end(video.buffered.length - 1);
        const lag = end - video.currentTime;
        info.lag_ms = Math.round(lag * 1000);
        if (lag > opt.maxLag || video.currentTime < video.buffered.start(video.buffered.length - 1)) {
          video.currentTime = Math.max(video.buffered.start(video.buffered.length - 1), end - 0.04);
          info.drops++;
        }
        if (video.paused) video.play().catch(() => {});
        info.drift_ms = drift;
        if (now - lastReport > 1000) {
          lastReport = now;
          if (windowMin !== Infinity) drift = Math.round(windowMin * 1000);
          windowMin = Infinity;
          fetch(`${base}/feedback?id=${id}&drift=${drift}`, { cache: "no-store" }).catch(() => {});
        }
        if (drift > opt.resyncMs) {
          if (driftHigh === null) driftHigh = now;
          else if (now - driftHigh > opt.resyncHoldMs) { info.resyncs++; restart("延迟过大，重新同步"); return; }
        } else driftHigh = null;
        if (!sb.updating && video.currentTime - video.buffered.start(0) > opt.keep * 2) {
          try { sb.remove(0, video.currentTime - opt.keep); } catch (e) { /* busy: next tick */ }
        }
      }
      say(info.connected ? `H.264 ${info.kbps} kbit/s · ${info.fps} fps · 缓冲 ${info.lag_ms == null ? "—" : info.lag_ms + " ms"}` +
                           (drift > 300 ? ` · 网络积压 ${drift} ms` : "")
                         : "视频连接中…");
    }

    async function read() {
      abort = new AbortController();
      const response = await fetch(base + "/video.mp4", { signal: abort.signal, cache: "no-store" });
      if (!response.ok || !response.body) throw new Error("HTTP " + response.status);
      const reader = response.body.getReader();
      let pending = new Uint8Array(0), init = null;
      info.connected = true;
      for (;;) {
        const { value, done } = await reader.read();
        if (done) throw new Error("stream ended");
        bytes.push([performance.now(), value.length]);
        pending = concat(pending, value);
        // cut whole top-level boxes: the init segment (ftyp + moov) once, then moof + mdat pairs
        let i = 0;
        while (pending.length - i >= 8) {
          const size = u32(pending, i);
          if (size < 8 || pending.length - i < size) break;
          const kind = type(pending, i);
          if (kind === "moov" || kind === "ftyp") {
            if (kind === "moov") {
              init = pending.slice(0, i + size);          // ftyp + moov
              if (!sb) {
                sb = ms.addSourceBuffer(`video/mp4; codecs="${codecOf(init)}"`);
                sb.mode = "segments";
                sb.addEventListener("updateend", pump);
              }
              queue.push(init);
              pending = pending.slice(i + size); i = 0;
              continue;
            }
            i += size; continue;
          }
          if (kind === "mdat") {
            const dec = decodeTime(pending, 0, i);
            if (dec !== null) {             // drift: how much later than the earliest this picture arrives
              const d = performance.now() / 1000 - dec;
              baseline = Math.min(baseline, d); windowMin = Math.min(windowMin, d - baseline);
            }
            queue.push(pending.slice(0, i + size)); frames.push(performance.now());
            pending = pending.slice(i + size); i = 0;
            continue;
          }
          i += size;                    // moof: wait for its mdat
        }
        pump();
      }
    }

    function restart(why) {
      stop(); say("视频重连：" + why);
      retry = setTimeout(start, why.startsWith("延迟") ? 0 : 1000);
    }

    function start() {
      if (running) return;
      running = true; clearTimeout(retry);
      ms = new MS(); sb = null; queue = []; baseline = Infinity; drift = 0; windowMin = Infinity; driftHigh = null;
      if (window.ManagedMediaSource) video.disableRemotePlayback = true;
      video.src = URL.createObjectURL(ms);
      ms.addEventListener("sourceopen", () => {
        read().catch(e => { if (running) restart(e.message || String(e)); });
      }, { once: true });
      video.muted = true; video.play().catch(() => {});
      timer = setInterval(tick, 250);
    }

    function stop() {
      running = false; info.connected = false;
      clearInterval(timer); clearTimeout(retry);
      if (abort) abort.abort();
      abort = null; sb = null; queue = [];
      if (video.src) { URL.revokeObjectURL(video.src); video.removeAttribute("src"); video.load(); }
    }

    start();
    return { start, stop, info, get running() { return running; } };
  }

  window.Go2Video = { attach, supported: !!MS };
})();
