"""The network-condition grid.

Four factors, four levels each, laid out on an OA(16,5,4,2).  Level values were
chosen to span regimes that behave *qualitatively* differently, not just
numerically: 5 ms is a CDN edge, 250 ms is satellite; 1 Mbps forces an ABR
player down its whole ladder while 100 Mbps never constrains it.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .oa import orthogonal_array_25

# level -> physical value. 5 levels each (was 4) -- finer resolution for a
# more statistically robust domain probe, via the OA(25,6,5,2) design.
RTT_MS = [5.0, 25.0, 60.0, 140.0, 280.0]
JITTER_MS = [0.0, 3.0, 10.0, 25.0, 55.0]
LOSS_PCT = [0.0, 0.1, 0.5, 1.5, 4.0]
BW_MBPS = [150.0, 50.0, 18.0, 6.0, 1.2]


@dataclass(frozen=True)
class Condition:
    cid: int
    rtt_ms: float
    jitter_ms: float
    loss_pct: float
    bw_mbps: float

    # levels retained so the evaluation code can group by factor
    rtt_lvl: int
    jitter_lvl: int
    loss_lvl: int
    bw_lvl: int

    @property
    def name(self) -> str:
        return f"c{self.cid:02d}"

    def as_dict(self) -> dict:
        return asdict(self)

    def vector(self) -> np.ndarray:
        """The *true* condition, used only for evaluation -- never as a model input."""
        return np.array(
            [self.rtt_ms, self.jitter_ms, self.loss_pct, self.bw_mbps], dtype=np.float32
        )


def condition_grid() -> list[Condition]:
    oa = orthogonal_array_25()
    out = []
    for cid, row in enumerate(oa):
        r, j, l, b = int(row[0]), int(row[1]), int(row[2]), int(row[3])
        out.append(
            Condition(
                cid=cid,
                rtt_ms=RTT_MS[r],
                jitter_ms=JITTER_MS[j],
                loss_pct=LOSS_PCT[l],
                bw_mbps=BW_MBPS[b],
                rtt_lvl=r,
                jitter_lvl=j,
                loss_lvl=l,
                bw_lvl=b,
            )
        )
    return out


def benign_condition() -> Condition:
    """An unconstrained path -- the reference for 'what the application wanted'."""
    return Condition(0, 5.0, 0.0, 0.0, 150.0, 0, 0, 0, 0)
