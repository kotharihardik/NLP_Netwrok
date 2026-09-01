"""Simulation driver: application demand -> channel -> observed packets.

The engine owns three things the apps and the channel must not:

  Reorder horizon.  A bidirectional app naturally emits locally out of order --
  an echo scheduled at t+RTT is yielded before the next keystroke at t+gap when
  gap < RTT.  Rather than contort the apps into emitting a globally sorted
  stream, the engine buffers into a heap and only commits an event once nothing
  earlier can still arrive.  The horizon is a few RTTs, so feedback stays fresh.

  Feedback.  What an *endpoint* knows: its own RTT including standing queue, its
  recent goodput, and its losses.  This is deliberately separate from what the
  passive feature extractor can estimate from the wire (flowprism.features),
  which is a much weaker signal.  Keeping the two apart is what stops the
  simulator from leaking privileged information into the model.

  Truncation.  Generators are lazy, so stopping the loop stops the work.  A
  greedy bulk transfer would otherwise happily emit millions of events.
"""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .apps import App, Feedback
from .channel import DOWN, Channel, packetise
from .conditions import Condition


@dataclass
class FlowTrace:
    """One simulated flow, as an observer at the client would record it."""

    app: str
    qos: str
    condition: Condition
    seed: int
    t: np.ndarray          # observation time, seconds from flow start
    direction: np.ndarray  # +1 downstream, -1 upstream
    size: np.ndarray       # wire size in bytes
    queue_delay: np.ndarray  # ground truth, evaluation only -- never a feature
    n_offered: int = 0
    n_dropped: int = 0
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.t.size)


def simulate(
    app: App,
    cond: Condition,
    seed: int,
    duration_s: float = 60.0,
    max_packets: int = 4096,
    reorder_horizon_s: float | None = None,
) -> FlowTrace:
    rng = np.random.default_rng(seed)
    ch = Channel(cond.rtt_ms, cond.jitter_ms, cond.loss_pct, cond.bw_mbps, rng)
    base_rtt = cond.rtt_ms / 1000.0
    fb = Feedback(base_rtt)
    horizon = reorder_horizon_s if reorder_horizon_s is not None else max(1.0, 6 * base_rtt)

    gen = app.run(fb, rng, duration_s)
    heap: list[tuple[float, int, int, int]] = []
    tie = 0
    pulled_max = -np.inf
    exhausted = False

    obs_t: list[float] = []
    obs_d: list[int] = []
    obs_s: list[int] = []
    obs_q: list[float] = []
    n_offered = n_dropped = 0

    # 1-second sliding window for the goodput estimate the app reacts to
    win: deque[tuple[float, int]] = deque()
    win_bytes = 0
    qd_ewma = 0.0

    while True:
        while not exhausted and (not heap or pulled_max - heap[0][0] < horizon):
            try:
                t_ev, d_ev, n_ev = next(gen)
            except StopIteration:
                exhausted = True
                break
            pulled_max = max(pulled_max, t_ev)
            heapq.heappush(heap, (t_ev, tie, d_ev, n_ev))
            tie += 1
        if not heap:
            break

        t_ev, _, d_ev, n_ev = heapq.heappop(heap)
        if t_ev > duration_s:
            break

        for k, sz in enumerate(packetise(n_ev)):
            n_offered += 1
            o, _delay = ch.deliver(t_ev + k * 1e-6, d_ev, sz)
            if o is None:
                n_dropped += 1
                fb.note_loss()
                continue
            obs_t.append(o.t)
            obs_d.append(o.direction)
            obs_s.append(o.size)
            obs_q.append(o.queue_delay)

            if o.direction == DOWN:
                win.append((o.t, o.size))
                win_bytes += o.size
                while win and o.t - win[0][0] > 1.0:
                    win_bytes -= win.popleft()[1]
                span = max(0.2, o.t - win[0][0]) if win else 1.0
                fb.thr_down_bps = 0.7 * fb.thr_down_bps + 0.3 * (win_bytes * 8 / span)
                qd_ewma = 0.9 * qd_ewma + 0.1 * o.queue_delay
                fb.rtt_s = base_rtt + qd_ewma

        if len(obs_t) >= max_packets:
            break

    order = np.argsort(np.asarray(obs_t, dtype=np.float64), kind="stable")
    t = np.asarray(obs_t, dtype=np.float64)[order]
    d = np.asarray(obs_d, dtype=np.int8)[order]
    s = np.asarray(obs_s, dtype=np.int32)[order]
    q = np.asarray(obs_q, dtype=np.float32)[order]
    if t.size > max_packets:
        # the per-event check above only fires at event boundaries, so a single
        # multi-packet event (e.g. one video segment) can overshoot max_packets
        # by up to that event's packet count; trim to the first max_packets in
        # time order, matching flowd's own "first N packets" truncation semantics
        t, d, s, q = t[:max_packets], d[:max_packets], s[:max_packets], q[:max_packets]
    t = t - t[0] if t.size else t
    return FlowTrace(
        app=app.name,
        qos=app.qos,
        condition=cond,
        seed=seed,
        t=t,
        direction=d,
        size=s,
        queue_delay=q,
        n_offered=n_offered,
        n_dropped=n_dropped,
    )
