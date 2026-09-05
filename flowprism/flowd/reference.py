"""Reference assembler: streaming, one packet at a time, deliberately obvious.

This is the model of the live system -- it never sees the future, it bounds its
own memory, and it emits records as flows expire.  It is also the oracle the
vectorised implementation is tested against, so it is written for clarity over
speed and should stay that way.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .keys import canonical_key, parse_l3l4
from .pcapreader import read_packets
from .record import FlowRecord
from .semantics import ACTIVE_TIMEOUT_S, IDLE_TIMEOUT_S, MAX_PACKETS
from .timerwheel import TimerWheel


@dataclass
class _Open:
    a_ip: int
    a_port: int
    b_ip: int
    b_port: int
    proto: int
    t0: float
    t_last: float
    ts: list = field(default_factory=list)
    dirs: list = field(default_factory=list)
    sizes: list = field(default_factory=list)
    ttls: list = field(default_factory=list)
    n_packets: int = 0
    n_bytes: int = 0
    n_up: int = 0
    n_down: int = 0
    bytes_up: int = 0
    bytes_down: int = 0
    truncated: bool = False


class ReferenceAssembler:
    def __init__(self, idle_timeout_s=IDLE_TIMEOUT_S, active_timeout_s=ACTIVE_TIMEOUT_S,
                 max_packets=MAX_PACKETS, max_flows=100_000):
        self.idle = idle_timeout_s
        self.active = active_timeout_s
        self.max_packets = max_packets
        self.max_flows = max_flows
        self.open: dict[tuple, _Open] = {}
        self._started = False
        self.last_ts = 0.0
        self.wheel = TimerWheel()
        self.evicted = 0

    # -- lifecycle ---------------------------------------------------------
    def _emit(self, key, o: _Open, reason: str) -> FlowRecord:
        ts = np.asarray(o.ts, dtype=np.float64)
        dt = np.zeros_like(ts, dtype=np.float32)
        if ts.size > 1:
            dt[1:] = np.diff(ts).astype(np.float32)
        return FlowRecord(
            a_ip=o.a_ip, a_port=o.a_port, b_ip=o.b_ip, b_port=o.b_port, proto=o.proto,
            t0=o.t0, dt=dt,
            direction=np.asarray(o.dirs, dtype=np.int8),
            size=np.asarray(o.sizes, dtype=np.int32),
            ttl=np.asarray(o.ttls, dtype=np.int16),
            n_packets=o.n_packets, n_bytes=o.n_bytes,
            n_up=o.n_up, n_down=o.n_down,
            bytes_up=o.bytes_up, bytes_down=o.bytes_down,
            duration=float(o.t_last - o.t0), truncated=o.truncated, close_reason=reason,
        )

    def _close(self, key, reason: str, out: list) -> None:
        o = self.open.pop(key, None)
        if o is not None:
            self.wheel.cancel(key)
            out.append(self._emit(key, o, reason))

    def _start(self, key, ts, f, i, out) -> _Open:
        if len(self.open) >= self.max_flows:
            # bounded memory: shed the flow that has been quiet longest
            oldest = min(self.open, key=lambda k: self.open[k].t_last)
            self._close(oldest, "evict", out)
            self.evicted += 1
        o = _Open(
            a_ip=int(f["src_ip"][i]), a_port=int(f["src_port"][i]),
            b_ip=int(f["dst_ip"][i]), b_port=int(f["dst_port"][i]),
            proto=int(f["proto"][i]), t0=ts, t_last=ts,
        )
        self.open[key] = o
        return o

    # -- ingest ------------------------------------------------------------
    def push(self, ts: float, orig_len: int, f: dict, i: int, key: tuple) -> list[FlowRecord]:
        out: list[FlowRecord] = []
        if not self._started:
            self.wheel.start(ts)
            self._started = True
        for expired in self.wheel.advance(ts):
            self._close(expired, "idle", out)

        o = self.open.get(key)
        if o is not None and ts - o.t_last > self.idle:
            self._close(key, "idle", out)
            o = None
        if o is not None and ts - o.t0 > self.active:
            self._close(key, "active", out)
            o = None
        if o is None:
            o = self._start(key, ts, f, i, out)

        direction = -1 if (int(f["src_ip"][i]) == o.a_ip
                           and int(f["src_port"][i]) == o.a_port) else 1
        o.n_packets += 1
        o.n_bytes += int(orig_len)
        if direction < 0:
            o.n_up += 1
            o.bytes_up += int(orig_len)
        else:
            o.n_down += 1
            o.bytes_down += int(orig_len)
        if len(o.ts) < self.max_packets:
            o.ts.append(ts)
            o.dirs.append(direction)
            o.sizes.append(int(orig_len))
            o.ttls.append(int(f["ttl"][i]))
        else:
            o.truncated = True
        o.t_last = ts
        self.last_ts = ts
        self.wheel.schedule(key, self.idle, at=ts)
        return out

    def flush(self) -> list[FlowRecord]:
        """Close what is still open at end of capture.

        The reason is decided by comparing against the last packet seen on the
        wire, not by whether the wheel happened to fire.  The wheel schedules on
        a 250 ms tick grid, so a flow can go idle inside the final tick and
        still be open here -- that is an artefact of the scheduler, not a
        different fact about the flow, and the record should not depend on it.
        """
        out: list[FlowRecord] = []
        for key in list(self.open):
            o = self.open[key]
            reason = "idle" if (self.last_ts - o.t_last) > self.idle else "eof"
            self._close(key, reason, out)
        return out


def assemble_reference(path, **kw) -> list[FlowRecord]:
    ts, orig, _incl, hdrs = read_packets(path)
    f = parse_l3l4(hdrs)
    lo_ip, lo_pt, hi_ip, hi_pt, proto, _sw = canonical_key(
        f["src_ip"], f["dst_ip"], f["src_port"], f["dst_port"], f["proto"])
    asm = ReferenceAssembler(**kw)
    out: list[FlowRecord] = []
    for i in range(ts.size):
        if not f["ok"][i]:
            continue
        key = (int(lo_ip[i]), int(lo_pt[i]), int(hi_ip[i]), int(hi_pt[i]), int(proto[i]))
        out.extend(asm.push(float(ts[i]), int(orig[i]), f, i, key))
    out.extend(asm.flush())
    return out
