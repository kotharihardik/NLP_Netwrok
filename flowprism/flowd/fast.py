"""Vectorised batch assembler.

Same semantics as `reference.py`, opposite strategy: read the whole capture,
sort once, and do the grouping and splitting in NumPy so there is no
Python-level loop over packets.  The only loops left run over *flows* and over
*cut points*, both of which are orders of magnitude fewer than packets.

Two details worth knowing:

  Grouping is on the full canonical 5-tuple, not on its hash.  The hash exists
  for sharding across workers; using it to group would silently merge two flows
  on a 64-bit collision, and at collector scale that eventually happens.

  Idle splitting is a vectorised diff, but the active timeout is sequentially
  dependent -- where you cut depends on where you last cut.  It is resolved
  with `searchsorted` over cut points rather than a scan over packets, so the
  cost is proportional to the number of cuts.
"""

from __future__ import annotations

import numpy as np

from .keys import canonical_key, parse_l3l4
from .pcapreader import read_packets
from .record import FlowRecord
from .semantics import ACTIVE_TIMEOUT_S, IDLE_TIMEOUT_S, MAX_PACKETS


def _segment_bounds(ts: np.ndarray, idle: float, active: float, t_end: float) -> list[tuple[int, int, str]]:
    """Split one key's time-ordered packets into flows. Returns (start, stop, reason)."""
    n = ts.size
    idle_break = np.flatnonzero(np.diff(ts) > idle) + 1
    edges = np.concatenate(([0], idle_break, [n]))
    out: list[tuple[int, int, str]] = []
    for s, e in zip(edges[:-1], edges[1:]):
        if e != n:
            reason_at_end = "idle"  # a later packet on this key proves the gap
        else:
            # the key is done, but the capture may not be -- other flows keep
            # the clock running, and a live assembler would have timed this out
            reason_at_end = "idle" if (t_end - ts[e - 1]) > idle else "eof"
        cur = int(s)
        while True:
            # first index strictly beyond the active window measured from `cur`
            cut = int(np.searchsorted(ts[cur:e], ts[cur] + active, side="right")) + cur
            if cut >= e:
                out.append((cur, int(e), reason_at_end))
                break
            out.append((cur, cut, "active"))
            cur = cut
    return out


def assemble_fast(path, idle_timeout_s=IDLE_TIMEOUT_S, active_timeout_s=ACTIVE_TIMEOUT_S,
                  max_packets=MAX_PACKETS, max_flows=None) -> list[FlowRecord]:
    ts, orig, _incl, hdrs = read_packets(path)
    f = parse_l3l4(hdrs)
    keep = f["ok"]
    if not keep.any():
        return []
    ts, orig = ts[keep], orig[keep]
    src_ip, dst_ip = f["src_ip"][keep], f["dst_ip"][keep]
    src_pt, dst_pt = f["src_port"][keep], f["dst_port"][keep]
    proto, ttl = f["proto"][keep], f["ttl"][keep]

    lo_ip, lo_pt, hi_ip, hi_pt, pr, _sw = canonical_key(src_ip, dst_ip, src_pt, dst_pt, proto)

    # the true end of the capture, independent of any later reordering -- NOT
    # ts[-1] after the lexsort below, which is the last element in KEY order
    # and can be an arbitrarily early packet.  A tail segment's close reason
    # depends on whether the whole capture ran on past its idle timeout, so
    # this has to be the real maximum, not "whatever sorts last by key".
    capture_end = float(ts.max())

    # sort by full key, then time; np.lexsort takes keys last-significant first
    order = np.lexsort((ts, pr, hi_pt, hi_ip, lo_pt, lo_ip))
    lo_ip, lo_pt, hi_ip, hi_pt, pr = (a[order] for a in (lo_ip, lo_pt, hi_ip, hi_pt, pr))
    ts, orig, ttl = ts[order], orig[order], ttl[order]
    src_ip, src_pt = src_ip[order], src_pt[order]

    changed = np.zeros(ts.size, dtype=bool)
    changed[0] = True
    for a in (lo_ip, lo_pt, hi_ip, hi_pt, pr):
        changed[1:] |= a[1:] != a[:-1]
    group_starts = np.flatnonzero(changed)
    group_edges = np.append(group_starts, ts.size)

    out: list[FlowRecord] = []
    for gs, ge in zip(group_edges[:-1], group_edges[1:]):
        g = slice(int(gs), int(ge))
        g_ts = ts[g]
        for s, e, reason in _segment_bounds(g_ts, idle_timeout_s, active_timeout_s,
                                            capture_end):
            sl = slice(int(gs) + s, int(gs) + e)
            f_ts, f_sz, f_ttl = ts[sl], orig[sl], ttl[sl]
            a_ip, a_pt = int(src_ip[sl][0]), int(src_pt[sl][0])
            is_up = (src_ip[sl] == a_ip) & (src_pt[sl] == a_pt)
            direction = np.where(is_up, -1, 1).astype(np.int8)

            b_ip = int(lo_ip[sl][0]) if int(hi_ip[sl][0]) == a_ip and int(hi_pt[sl][0]) == a_pt \
                else int(hi_ip[sl][0])
            b_pt = int(lo_pt[sl][0]) if int(hi_ip[sl][0]) == a_ip and int(hi_pt[sl][0]) == a_pt \
                else int(hi_pt[sl][0])

            k = min(max_packets, f_ts.size)
            dt = np.zeros(k, dtype=np.float32)
            if k > 1:
                dt[1:] = np.diff(f_ts[:k]).astype(np.float32)
            out.append(FlowRecord(
                a_ip=a_ip, a_port=a_pt, b_ip=b_ip, b_port=b_pt, proto=int(pr[sl][0]),
                t0=float(f_ts[0]), dt=dt,
                direction=direction[:k], size=f_sz[:k].astype(np.int32),
                ttl=f_ttl[:k].astype(np.int16),
                n_packets=int(f_ts.size), n_bytes=int(f_sz.sum()),
                n_up=int(is_up.sum()), n_down=int((~is_up).sum()),
                bytes_up=int(f_sz[is_up].sum()), bytes_down=int(f_sz[~is_up].sum()),
                duration=float(f_ts[-1] - f_ts[0]),
                truncated=bool(f_ts.size > max_packets), close_reason=reason,
            ))
    out.sort(key=lambda r: (r.t0, r.a_ip, r.a_port))
    return out
