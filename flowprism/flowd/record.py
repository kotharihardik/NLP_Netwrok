"""What flowd emits.

flowd's job stops at assembly.  It hands on the packet *events* and exact
counters; turning those into model inputs is `flowprism.features`, and the
split is deliberate -- the assembler is the piece that has to be fast and
correct, and it should not need to change when the feature set does.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DOWN, UP = 1, -1


@dataclass
class FlowRecord:
    # canonical key: endpoint that spoke first is "a"
    a_ip: int
    a_port: int
    b_ip: int
    b_port: int
    proto: int

    t0: float                 # epoch seconds of the first packet
    dt: np.ndarray            # float32, seconds since previous packet (dt[0] = 0)
    direction: np.ndarray     # int8, +1 toward the initiator, -1 from it
    size: np.ndarray          # int32, original wire length
    ttl: np.ndarray           # int16, IP TTL -- leakage-suspect, kept behind a flag

    n_packets: int            # totals over the WHOLE flow, not just the kept prefix
    n_bytes: int
    n_up: int
    n_down: int
    bytes_up: int
    bytes_down: int
    duration: float
    truncated: bool           # more packets existed than were retained
    close_reason: str         # "idle" | "active" | "eof"

    label: dict = field(default_factory=dict)  # provenance, never a model input

    def __len__(self) -> int:
        return int(self.dt.size)

    def signature(self) -> tuple:
        """Everything two implementations must agree on, for differential tests."""
        return (
            self.a_ip, self.a_port, self.b_ip, self.b_port, self.proto,
            round(self.t0, 6), self.n_packets, self.n_bytes, self.n_up, self.n_down,
            self.bytes_up, self.bytes_down, round(self.duration, 6),
            self.truncated, self.close_reason,
            tuple(np.round(self.dt, 6).tolist()),
            tuple(self.direction.tolist()),
            tuple(self.size.tolist()),
        )
