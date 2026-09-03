"""pcap reader.

Written against the file format rather than against a library for two reasons:
the record header's `orig_len` is the field this whole project depends on and
the convenience iterators in most libraries hand you the *truncated* buffer
instead; and a hand-written reader is the thing that can be made fast later.
`tests/test_pcapreader.py` differential-tests it against dpkt.

Two parse paths.  A snaplen-truncated capture where every packet exceeded the
snaplen has a constant record stride, which means the whole file can be read as
one structured NumPy array -- no Python-level loop at all.  When the stride is
not constant (short packets, or an untruncated capture) it falls back to a
sequential walk.  The fast path is checked, not assumed: `constant_stride`
verifies it before taking it.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PCAP_MAGIC_BE = 0xA1B2C3D4
PCAP_MAGIC_LE = 0xD4C3B2A1
PCAP_MAGIC_NS_BE = 0xA1B23C4D
PCAP_MAGIC_NS_LE = 0x4DC3B2A1
GLOBAL_HDR = 24
REC_HDR = 16


@dataclass
class PcapMeta:
    endian: str      # "!" or "<"
    nanos: bool
    snaplen: int
    linktype: int


class PcapFormatError(ValueError):
    pass


def read_global_header(buf: bytes) -> PcapMeta:
    if len(buf) < GLOBAL_HDR:
        raise PcapFormatError("file shorter than a pcap global header")
    magic_be = struct.unpack("!I", buf[:4])[0]
    if magic_be == PCAP_MAGIC_BE:
        endian, nanos = "!", False
    elif magic_be == PCAP_MAGIC_NS_BE:
        endian, nanos = "!", True
    else:
        magic_le = struct.unpack("<I", buf[:4])[0]
        if magic_le == PCAP_MAGIC_BE:
            endian, nanos = "<", False
        elif magic_le == PCAP_MAGIC_NS_BE:
            endian, nanos = "<", True
        else:
            raise PcapFormatError(f"bad magic 0x{magic_be:08x}")
    _, _, _, _, snaplen, linktype = struct.unpack(endian + "HHiIII", buf[4:GLOBAL_HDR])
    return PcapMeta(endian, nanos, snaplen, linktype)


def constant_stride(buf: bytes, meta: PcapMeta) -> int | None:
    """Return the fixed record stride if every record has one, else None.

    Cheap to check -- walk the headers only, skipping the payloads -- and it is
    what licenses the vectorised path below.
    """
    off, first = GLOBAL_HDR, None
    n = len(buf)
    while off + REC_HDR <= n:
        incl = struct.unpack_from(meta.endian + "I", buf, off + 8)[0]
        stride = REC_HDR + incl
        if first is None:
            first = stride
        elif stride != first:
            return None
        off += stride
    return first if off == n else None


def read_packets(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (ts_seconds, orig_len, incl_len, header_bytes_matrix).

    `header_bytes_matrix` is (n, k) uint8 of the first k captured bytes, k being
    min(incl_len) -- enough for the L2/L3/L4 headers this project parses.
    """
    buf = Path(path).read_bytes()
    meta = read_global_header(buf)
    stride = constant_stride(buf, meta)
    if stride is not None:
        return _read_vectorised(buf, meta, stride)
    return _read_sequential(buf, meta)


def _scale(meta: PcapMeta) -> float:
    return 1e-9 if meta.nanos else 1e-6


def _read_vectorised(buf, meta, stride):
    body = np.frombuffer(buf, dtype=np.uint8, offset=GLOBAL_HDR)
    n = body.size // stride
    body = body[: n * stride].reshape(n, stride)
    order = ">u4" if meta.endian == "!" else "<u4"
    hdr = body[:, :REC_HDR].copy().view(order)
    ts = hdr[:, 0].astype(np.float64) + hdr[:, 1].astype(np.float64) * _scale(meta)
    incl = hdr[:, 2].astype(np.int32)
    orig = hdr[:, 3].astype(np.int32)
    return ts, orig, incl, body[:, REC_HDR:].copy()


def _read_sequential(buf, meta):
    e, sc = meta.endian, _scale(meta)
    off, n = GLOBAL_HDR, len(buf)
    ts, orig, incl, raw = [], [], [], []
    while off + REC_HDR <= n:
        s, us, ic, og = struct.unpack_from(e + "IIII", buf, off)
        off += REC_HDR
        if off + ic > n:
            break  # truncated final record -- tcpdump killed mid-write
        ts.append(s + us * sc)
        orig.append(og)
        incl.append(ic)
        raw.append(buf[off : off + ic])
        off += ic
    if not ts:
        empty = np.zeros(0)
        return empty, empty.astype(np.int32), empty.astype(np.int32), np.zeros((0, 0), np.uint8)
    k = min(len(r) for r in raw)
    mat = np.frombuffer(b"".join(r[:k] for r in raw), dtype=np.uint8).reshape(len(raw), k)
    return (np.asarray(ts), np.asarray(orig, np.int32), np.asarray(incl, np.int32), mat)
