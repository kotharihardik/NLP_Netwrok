"""Flow keys.

A flow is bidirectional, so the key has to be direction-agnostic: the two
endpoints are sorted so that a packet either way hashes to the same bucket.
Direction is then recovered relative to whichever endpoint spoke first, which
is the closest thing to "the client" available without payload inspection.

Deliberately excluded from everything downstream: the addresses and ports
themselves.  They are needed here to *group* packets, and they must not leave
this module as model features -- port is the DPI shortcut this project exists
to avoid using.
"""

from __future__ import annotations

import numpy as np

ETH_HDR = 14
IPV4_MIN = 20


def parse_l3l4(hdrs: np.ndarray) -> dict[str, np.ndarray]:
    """Vectorised IPv4 + TCP/UDP header parse over an (n, k) uint8 matrix."""
    n = hdrs.shape[0]
    if n == 0 or hdrs.shape[1] < ETH_HDR + IPV4_MIN + 4:
        z = np.zeros(n, dtype=np.int64)
        return {"ok": np.zeros(n, bool), "src_ip": z, "dst_ip": z,
                "src_port": z, "dst_port": z, "proto": z, "ttl": z}

    ethertype = hdrs[:, 12].astype(np.int64) * 256 + hdrs[:, 13]
    ip = hdrs[:, ETH_HDR:]
    version = ip[:, 0] >> 4
    ihl = (ip[:, 0] & 0x0F).astype(np.int64) * 4
    ok = (ethertype == 0x0800) & (version == 4) & (ihl >= IPV4_MIN)

    ttl = ip[:, 8].astype(np.int64)
    proto = ip[:, 9].astype(np.int64)
    src_ip = (ip[:, 12].astype(np.int64) << 24 | ip[:, 13].astype(np.int64) << 16
              | ip[:, 14].astype(np.int64) << 8 | ip[:, 15].astype(np.int64))
    dst_ip = (ip[:, 16].astype(np.int64) << 24 | ip[:, 17].astype(np.int64) << 16
              | ip[:, 18].astype(np.int64) << 8 | ip[:, 19].astype(np.int64))

    # ports live at the start of the L4 header, whose offset depends on IHL
    max_off = hdrs.shape[1] - ETH_HDR - 4
    l4 = np.clip(ihl, 0, max_off)
    rows = np.arange(n)
    src_port = ip[rows, l4].astype(np.int64) * 256 + ip[rows, l4 + 1]
    dst_port = ip[rows, l4 + 2].astype(np.int64) * 256 + ip[rows, l4 + 3]
    has_ports = (proto == 6) | (proto == 17)
    src_port = np.where(has_ports, src_port, 0)
    dst_port = np.where(has_ports, dst_port, 0)
    return {"ok": ok, "src_ip": src_ip, "dst_ip": dst_ip,
            "src_port": src_port, "dst_port": dst_port, "proto": proto, "ttl": ttl}


_MIX = np.uint64(0x9E3779B97F4A7C15)


def canonical_key(src_ip, dst_ip, src_port, dst_port, proto):
    """Endpoint-sorted key.  Returns (lo_ip, lo_port, hi_ip, hi_port, proto, swapped)."""
    a = (np.asarray(src_ip, np.int64), np.asarray(src_port, np.int64))
    b = (np.asarray(dst_ip, np.int64), np.asarray(dst_port, np.int64))
    swap = (a[0] > b[0]) | ((a[0] == b[0]) & (a[1] > b[1]))
    lo_ip = np.where(swap, b[0], a[0])
    lo_pt = np.where(swap, b[1], a[1])
    hi_ip = np.where(swap, a[0], b[0])
    hi_pt = np.where(swap, a[1], b[1])
    return lo_ip, lo_pt, hi_ip, hi_pt, np.asarray(proto, np.int64), swap


def key_hash(lo_ip, lo_pt, hi_ip, hi_pt, proto) -> np.ndarray:
    """64-bit mix.  Collisions are possible and the table verifies the full key."""
    h = np.zeros(np.asarray(lo_ip).shape, dtype=np.uint64)
    for part in (lo_ip, lo_pt, hi_ip, hi_pt, proto):
        h ^= np.asarray(part).astype(np.uint64)
        h = (h * _MIX) & np.uint64(0xFFFFFFFFFFFFFFFF)
        h ^= h >> np.uint64(29)
    return h
