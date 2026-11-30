"""A minimal fragmented-MP4 (fMP4) muxer for one live H.264 track: what a browser's Media Source Extensions play.

No dependencies (the Go2 dock's system Python has GStreamer but no PyAV): H.264 access units in Annex B (start
codes, as nvv4l2h264enc + h264parse emit them) in, ISO BMFF out:

    mux = Fmp4Muxer(width, height)
    for au, t in frames:                      # one access unit (all NAL units of one frame) and its capture time (s)
        out = mux.add(au, t)                  # -> bytes of one fragment (moof + mdat), or b"" before the first SPS/PPS
    mux.init                                  # the initialisation segment (ftyp + moov), known after the first keyframe

One fragment per frame keeps latency at one frame. Decode times come from the capture times (90 kHz), so the
timeline follows the camera even when frames arrive irregularly. SPS / PPS / AUD / SEI are taken out of the
samples (avc1: parameter sets live in the avcC box); a changed SPS or PPS starts a new init segment (`mux.version`).
"""

from __future__ import annotations

import struct

TIMESCALE = 90000
KEY_FLAGS = 0x02000000          # sample_depends_on = 2 (an I frame), not a non-sync sample
DELTA_FLAGS = 0x01010000        # sample_depends_on = 1, sample_is_non_sync_sample = 1


# ============================================================================================ H.264 bits
def split_nals(data: bytes) -> list[bytes]:
    """Annex B (00 00 01 / 00 00 00 01 start codes) -> NAL units without start codes"""
    out, i, n = [], 0, len(data)
    starts = []
    while i < n - 2:
        j = data.find(b"\x00\x00\x01", i)
        if j < 0:
            break
        starts.append(j + 3)
        i = j + 3
    for k, s in enumerate(starts):
        e = starts[k + 1] - 3 if k + 1 < len(starts) else n
        nal = data[s:e]
        while nal.endswith(b"\x00") and k + 1 < len(starts):       # the 4-byte start code's leading zero
            nal = nal[:-1]
        if nal:
            out.append(nal)
    return out


def nal_type(nal: bytes) -> int:
    return nal[0] & 0x1F


def codec_string(sps: bytes) -> str:
    """the MIME codecs parameter, e.g. avc1.42e01f"""
    return "avc1.%02x%02x%02x" % (sps[1], sps[2], sps[3])


# ============================================================================================ ISO BMFF boxes
def box(kind: bytes, *parts: bytes) -> bytes:
    body = b"".join(parts)
    return struct.pack(">I", 8 + len(body)) + kind + body


def full(kind: bytes, version: int, flags: int, *parts: bytes) -> bytes:
    return box(kind, struct.pack(">I", (version << 24) | flags), *parts)


UNITY = struct.pack(">9I", 0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000)


def avcc(sps: bytes, pps: bytes) -> bytes:
    return box(b"avcC", bytes([1, sps[1], sps[2], sps[3], 0xFF, 0xE1]), struct.pack(">H", len(sps)), sps,
               b"\x01", struct.pack(">H", len(pps)), pps)


def init_segment(width: int, height: int, sps: bytes, pps: bytes, track=1) -> bytes:
    ftyp = box(b"ftyp", b"isom", struct.pack(">I", 0x200), b"isomiso6avc1mp41")
    mvhd = full(b"mvhd", 0, 0, struct.pack(">IIII", 0, 0, 1000, 0), struct.pack(">IH", 0x10000, 0x100),
                b"\x00" * 10, UNITY, b"\x00" * 24, struct.pack(">I", track + 1))
    tkhd = full(b"tkhd", 0, 3, struct.pack(">IIIII", 0, 0, track, 0, 0), b"\x00" * 8,
                struct.pack(">HHHH", 0, 0, 0, 0), UNITY, struct.pack(">II", width << 16, height << 16))
    mdhd = full(b"mdhd", 0, 0, struct.pack(">IIII", 0, 0, TIMESCALE, 0), struct.pack(">HH", 0x55C4, 0))
    hdlr = full(b"hdlr", 0, 0, b"\x00" * 4, b"vide", b"\x00" * 12, b"video\x00")
    avc1 = box(b"avc1", b"\x00" * 6, struct.pack(">H", 1), b"\x00" * 16, struct.pack(">HH", width, height),
               struct.pack(">II", 0x480000, 0x480000), b"\x00" * 4, struct.pack(">H", 1), b"\x00" * 32,
               struct.pack(">Hh", 0x18, -1), avcc(sps, pps))
    stbl = box(b"stbl", full(b"stsd", 0, 0, struct.pack(">I", 1), avc1), full(b"stts", 0, 0, b"\x00" * 4),
               full(b"stsc", 0, 0, b"\x00" * 4), full(b"stsz", 0, 0, b"\x00" * 8), full(b"stco", 0, 0, b"\x00" * 4))
    dinf = box(b"dinf", full(b"dref", 0, 0, struct.pack(">I", 1), full(b"url ", 0, 1)))
    minf = box(b"minf", full(b"vmhd", 0, 1, b"\x00" * 8), dinf, stbl)
    trak = box(b"trak", tkhd, box(b"mdia", mdhd, hdlr, minf))
    mvex = box(b"mvex", full(b"trex", 0, 0, struct.pack(">IIIII", track, 1, 0, 0, 0)))
    return ftyp + box(b"moov", mvhd, trak, mvex)


def fragment(seq: int, decode_time: int, duration: int, sample: bytes, key: bool, track=1) -> bytes:
    """moof + mdat of one sample (AVCC: 4-byte length-prefixed NAL units)"""
    def moof(offset):
        tfhd = full(b"tfhd", 0, 0x020000, struct.pack(">I", track))              # default-base-is-moof
        tfdt = full(b"tfdt", 1, 0, struct.pack(">Q", decode_time))
        trun = full(b"trun", 0, 0x000701, struct.pack(">Ii", 1, offset),          # data offset, duration, size, flags
                    struct.pack(">III", duration, len(sample), KEY_FLAGS if key else DELTA_FLAGS))
        return box(b"moof", full(b"mfhd", 0, 0, struct.pack(">I", seq)), box(b"traf", tfhd, tfdt, trun))
    size = len(moof(0))
    return moof(size + 8) + box(b"mdat", sample)


def read_boxes(data: bytes):
    """-> [(type, payload)] of the top-level boxes (tests, and the stream client)"""
    out, i = [], 0
    while i + 8 <= len(data):
        size, kind = struct.unpack(">I4s", data[i:i + 8])
        if size < 8 or i + size > len(data):
            break
        out.append((kind.decode("latin-1"), data[i + 8:i + size]))
        i += size
    return out


def fragment_info(moof_payload: bytes):
    """-> (sequence number, decode time, key) of one moof (the test client measures latency with it)"""
    inner = dict(read_boxes(moof_payload))
    seq = struct.unpack(">I", inner["mfhd"][4:8])[0]
    traf = dict(read_boxes(inner["traf"]))
    version = traf["tfdt"][0]
    decode = struct.unpack(">Q" if version == 1 else ">I", traf["tfdt"][4:12 if version == 1 else 8])[0]
    flags = struct.unpack(">I", traf["trun"][-4:])[0]
    return seq, decode, flags == KEY_FLAGS


# ============================================================================================ the muxer
class Fmp4Muxer:
    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        self.sps = self.pps = None
        self.init = b""
        self.version = 0                # +1 for every new init segment
        self.seq = 0
        self.t0 = None
        self.last_t = None
        self.last_duration = TIMESCALE // 10
        self.codec = ""
        self.last_key = False          # the last fragment add() returned starts with an IDR

    def add(self, au: bytes, t: float) -> bytes:
        """one access unit (Annex B) captured at t seconds -> one fragment; b"" while no SPS/PPS has been seen"""
        nals = split_nals(au)
        key = False
        sample = []
        sps, pps = self.sps, self.pps
        for nal in nals:
            kind = nal_type(nal)
            if kind == 7:
                sps = nal
            elif kind == 8:
                pps = nal
            elif kind in (9, 6):         # access unit delimiter, SEI: not needed by the decoder here
                continue
            else:
                key |= kind == 5
                sample.append(struct.pack(">I", len(nal)) + nal)
        if sps is not None and pps is not None and (sps != self.sps or pps != self.pps):
            self.sps, self.pps = sps, pps
            self.init = init_segment(self.width, self.height, sps, pps)
            self.codec = codec_string(sps)
            self.version += 1
        if not self.init or not sample:
            return b""
        if self.t0 is None:
            self.t0 = t
        decode = max(0, round((t - self.t0) * TIMESCALE))
        if self.last_t is not None:
            self.last_duration = max(1, round((t - self.last_t) * TIMESCALE))
        self.last_t = t
        self.seq += 1
        self.last_key = key
        return fragment(self.seq, decode, self.last_duration, b"".join(sample), key)
