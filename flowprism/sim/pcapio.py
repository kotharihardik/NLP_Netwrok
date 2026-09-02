"""Write simulated flows out as real, snaplen-truncated pcap files.

Everything downstream -- flow assembly, feature extraction, serving -- consumes
pcap, so the simulator has to produce the same bytes tcpdump would.  That is
what makes the pipeline a real one: the identical `flowd` that reads these
files reads a capture off en0 with no code path difference.

Truncation matters for disk.  A real capture run with `tcpdump -s 96` stores
only the headers but records the *original* wire length in the record header,
and every feature this project uses (size, direction, timing) survives that.
So a 60-second 30 Mbps XR flow costs ~450 KB on disk instead of 225 MB.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

PCAP_MAGIC = 0xA1B2C3D4
LINKTYPE_ETHERNET = 1
SNAPLEN = 96
HDR_LEN = 42  # Ethernet 14 + IPv4 20 + UDP 8
MIN_FRAME = 60


class FiveTuple:
    __slots__ = ("src_ip", "dst_ip", "src_port", "dst_port", "proto")

    def __init__(self, src_ip="10.0.0.7", dst_ip="203.0.113.42",
                 src_port=51000, dst_port=443, proto=17):
        self.src_ip, self.dst_ip = src_ip, dst_ip
        self.src_port, self.dst_port = src_port, dst_port
        self.proto = proto


def _ip_to_bytes(ip: str) -> bytes:
    return bytes(int(p) for p in ip.split("."))


def _frame(ft: FiveTuple, direction: int, wire_len: int) -> bytes:
    """Ethernet + IPv4 + UDP headers for one packet, client-relative direction."""
    if direction > 0:  # downstream: server -> client
        src_ip, dst_ip = ft.dst_ip, ft.src_ip
        sport, dport = ft.dst_port, ft.src_port
    else:
        src_ip, dst_ip = ft.src_ip, ft.dst_ip
        sport, dport = ft.src_port, ft.dst_port

    eth = b"\x02\x00\x00\x00\x00\x01" + b"\x02\x00\x00\x00\x00\x02" + struct.pack("!H", 0x0800)
    ip_total = max(28, wire_len - 14)
    ip = struct.pack(
        "!BBHHHBBH4s4s",
        0x45, 0x00, ip_total, 0x1234, 0x4000, 64, ft.proto, 0x0000,
        _ip_to_bytes(src_ip), _ip_to_bytes(dst_ip),
    )
    udp = struct.pack("!HHHH", sport, dport, max(8, ip_total - 20), 0x0000)
    return eth + ip + udp


def write_pcap(path: str | Path, t: np.ndarray, direction: np.ndarray, size: np.ndarray,
               ft: FiveTuple | None = None, t0_epoch: float = 1_735_689_600.0) -> int:
    """Write one flow.  Returns bytes written."""
    ft = ft or FiveTuple()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("!IHHiIII", PCAP_MAGIC, 2, 4, 0, 0, SNAPLEN, LINKTYPE_ETHERNET))
        for ti, di, si in zip(t, direction, size):
            wire = max(MIN_FRAME, int(si))
            hdr = _frame(ft, int(di), wire)
            incl = min(len(hdr), SNAPLEN)
            ts = t0_epoch + float(ti)
            f.write(struct.pack("!IIII", int(ts), int(round((ts % 1) * 1e6)) % 1_000_000,
                                incl, wire))
            f.write(hdr[:incl])
    return path.stat().st_size


def write_pcap_multi(path: str | Path, flows: list[tuple], t0_epoch: float = 1_735_689_600.0) -> int:
    """Write several concurrent flows into one interleaved capture.

    `flows` is a list of (t, direction, size, FiveTuple, offset_s).  Real
    captures contain many flows sharing a wire, and the assembler's whole job is
    to pull them apart again -- so tests and benchmarks need this, not the
    one-flow-per-file case.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    all_t, all_d, all_s, owner = [], [], [], []
    for i, (t, d, s, _ft, off) in enumerate(flows):
        all_t.append(np.asarray(t, dtype=np.float64) + off)
        all_d.append(np.asarray(d))
        all_s.append(np.asarray(s))
        owner.append(np.full(np.asarray(t).size, i, dtype=np.int32))
    t = np.concatenate(all_t); d = np.concatenate(all_d)
    s = np.concatenate(all_s); o = np.concatenate(owner)
    order = np.argsort(t, kind="stable")
    t, d, s, o = t[order], d[order], s[order], o[order]
    tuples = [fl[3] for fl in flows]

    with open(path, "wb") as f:
        f.write(struct.pack("!IHHiIII", PCAP_MAGIC, 2, 4, 0, 0, SNAPLEN, LINKTYPE_ETHERNET))
        for ti, di, si, oi in zip(t, d, s, o):
            wire = max(MIN_FRAME, int(si))
            hdr = _frame(tuples[int(oi)], int(di), wire)
            incl = min(len(hdr), SNAPLEN)
            ts = t0_epoch + float(ti)
            f.write(struct.pack("!IIII", int(ts), int(round((ts % 1) * 1e6)) % 1_000_000,
                                incl, wire))
            f.write(hdr[:incl])
    return path.stat().st_size
