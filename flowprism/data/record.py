"""The one record type every real corpus is converted into.

Both loaders (`cesnet.py`, `mirage.py`) turn their native format into a
`FlowRecord`, and every feature is computed from that -- so the two corpora get
byte-identical feature code, and a difference in results is a difference in the
data, not in how it was processed.

Deliberately absent: IP addresses and ports. The record type cannot carry
them, so no feature can accidentally leak a server identity into the model.
A port or /24 prefix would add accuracy on CESNET and be worthless (or
actively misleading) in a deployment where everything is UDP/443.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DOWN, UP = 1, -1


@dataclass
class FlowRecord:
    dt: np.ndarray            # float32 seconds since the previous packet (dt[0] = 0)
    direction: np.ndarray     # int8, +1 = server->client (down), -1 = client->server (up)
    size: np.ndarray          # int32 payload bytes

    n_packets: int            # totals over the WHOLE flow, not just the observed prefix
    n_bytes: int
    n_up: int
    n_down: int
    bytes_up: int
    bytes_down: int
    duration: float
    truncated: bool = False   # more packets existed than were retained
    label: dict = field(default_factory=dict)  # provenance, never a model input

    def __len__(self) -> int:
        return int(self.dt.size)

    @classmethod
    def from_packets(cls, dt, direction, size) -> "FlowRecord":
        """A record whose totals are computed from the observed packets only.

        This is what a streaming observer has at packet k: nothing about the
        future of the flow. Used for prefix contexts and perturbation tests.
        """
        dt = np.asarray(dt, dtype=np.float32)
        d = np.asarray(direction, dtype=np.int8)
        s = np.asarray(size, dtype=np.int32)
        down = d > 0
        return cls(dt=dt, direction=d, size=s,
                   n_packets=int(d.size), n_bytes=int(s.sum()),
                   n_up=int((~down).sum()), n_down=int(down.sum()),
                   bytes_up=int(s[~down].sum()), bytes_down=int(s[down].sum()),
                   duration=float(np.sum(dt, dtype=np.float64)))
