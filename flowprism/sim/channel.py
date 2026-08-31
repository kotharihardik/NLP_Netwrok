"""The nuisance channel.

This is the `c` of section 01: everything the network does to an application's
demand process before an observer sees it.  Four mechanisms, each chosen
because it leaves a *different* signature in packet timing:

  Bottleneck    work-conserving FIFO drained at a fixed rate.  Produces
                serialisation delay, standing queues (bufferbloat) and tail
                drop.  This is the mechanism that couples an application's own
                send rate to its observed delay -- the reason a high-bitrate
                flow on a thin link looks nothing like itself on a fat one.
  GilbertElliott two-state burst loss.  i.i.d. loss is a poor model: real loss
                clusters, and the cluster structure is visible in gap
                statistics.
  Jitter        AR(1)-correlated non-negative delay noise.  Uncorrelated jitter
                is trivially separable from real jitter, which is exactly the
                artefact this project warns about elsewhere.
  Propagation   fixed one-way delay.

The observer sits *at the client*, matching a host-based capture (tcpdump, or
PCAPdroid as used by the 5G dataset).  So downstream packets are observed after
the full path, and upstream packets are observed as they leave.  Upstream
timing is still shaped by the channel, but indirectly -- through the
application's reaction to delayed feedback, which is the interesting path.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MTU = 1500
DOWN = 1
UP = -1


class Bottleneck:
    """A single work-conserving FIFO queue drained at `rate_bps`.

    Tail-drops when the queue delay a packet would experience exceeds
    `max_queue_s`.  A shallow buffer drops early and keeps latency low; a deep
    one absorbs bursts and produces bufferbloat.  Default 250 ms is squarely in
    the bloated-consumer-CPE range, which is what makes the control loop in
    section 13 have something to fix.
    """

    __slots__ = ("rate_bps", "max_queue_s", "next_free")

    def __init__(self, rate_bps: float, max_queue_s: float = 0.25):
        self.rate_bps = rate_bps
        self.max_queue_s = max_queue_s
        self.next_free = 0.0

    def transmit(self, t_arrive: float, size_bytes: int) -> tuple[float, float, bool]:
        """Return (t_depart, queue_delay, dropped)."""
        start = max(t_arrive, self.next_free)
        qdelay = start - t_arrive
        if qdelay > self.max_queue_s:
            return t_arrive, qdelay, True
        depart = start + (size_bytes * 8.0) / self.rate_bps
        self.next_free = depart
        return depart, qdelay, False


class GilbertElliott:
    """Two-state burst-loss model.

    `loss_pct` is the target *stationary* loss rate; the good/bad transition
    probabilities are fixed so that bursts have a realistic mean length and the
    stationary rate matches what the condition grid asked for.
    """

    __slots__ = ("p_gb", "p_bg", "loss_good", "loss_bad", "bad", "rng")

    def __init__(self, loss_pct: float, rng: np.random.Generator):
        self.rng = rng
        self.bad = False
        if loss_pct <= 0:
            self.p_gb = self.p_bg = self.loss_good = self.loss_bad = 0.0
            return
        # mean burst length 1/p_bg ~= 8 packets; solve p_gb for the target rate.
        self.p_bg = 0.125
        self.loss_good = 0.0
        self.loss_bad = 0.5
        target = loss_pct / 100.0
        # pi_bad = p_gb / (p_gb + p_bg);  target = pi_bad * loss_bad
        pi_bad = min(0.95, target / self.loss_bad)
        self.p_gb = self.p_bg * pi_bad / max(1e-9, 1.0 - pi_bad)

    def drop(self) -> bool:
        if self.p_gb == 0.0 and self.p_bg == 0.0:
            return False
        if self.bad:
            if self.rng.random() < self.p_bg:
                self.bad = False
        else:
            if self.rng.random() < self.p_gb:
                self.bad = True
        p = self.loss_bad if self.bad else self.loss_good
        return self.rng.random() < p


class CorrelatedJitter:
    """AR(1) latent Gaussian folded to a non-negative delay."""

    __slots__ = ("sigma_s", "rho", "z", "rng")

    def __init__(self, jitter_ms: float, rng: np.random.Generator, rho: float = 0.7):
        self.sigma_s = jitter_ms / 1000.0
        self.rho = rho
        self.z = 0.0
        self.rng = rng

    def sample(self) -> float:
        if self.sigma_s <= 0:
            return 0.0
        self.z = self.rho * self.z + np.sqrt(1.0 - self.rho**2) * self.rng.standard_normal()
        return self.sigma_s * abs(self.z)


@dataclass
class Observation:
    t: float
    direction: int
    size: int
    is_retx: bool
    queue_delay: float  # ground truth, for evaluation only


class Channel:
    """Full path model.  `deliver` is the only entry point."""

    def __init__(self, rtt_ms: float, jitter_ms: float, loss_pct: float,
                 bw_mbps: float, rng: np.random.Generator,
                 max_queue_s: float = 0.25, uplink_ratio: float = 0.25):
        self.owd_s = (rtt_ms / 1000.0) / 2.0
        self.rtt_s = rtt_ms / 1000.0
        self.down = Bottleneck(bw_mbps * 1e6, max_queue_s)
        self.up = Bottleneck(bw_mbps * 1e6 * uplink_ratio, max_queue_s)
        self.loss = GilbertElliott(loss_pct, rng)
        self.jitter = CorrelatedJitter(jitter_ms, rng)
        self.rng = rng

    def deliver(self, t_send: float, direction: int, size: int) -> tuple[Observation | None, float]:
        """Push one packet through the path.

        Returns (observation or None if dropped, effective one-way delay).
        Upstream packets are observed at the client as they leave, so they are
        never dropped *from the observer's point of view* -- but they still
        consume uplink queue and can be lost in transit, which delays the
        feedback the application acts on.  That asymmetry is deliberate and
        matches what a host-based capture actually records.
        """
        link = self.down if direction == DOWN else self.up
        t_depart, qdelay, dropped = link.transmit(t_send, size)
        lost = dropped or self.loss.drop()

        if direction == UP:
            # observed at the client at send time regardless of what happens later
            obs = Observation(t_send, UP, size, False, qdelay)
            return (None if lost else obs), (t_depart - t_send) + self.owd_s

        if lost:
            return None, (t_depart - t_send) + self.owd_s
        t_obs = t_depart + self.owd_s + self.jitter.sample()
        return Observation(t_obs, DOWN, size, False, qdelay), t_obs - t_send


def packetise(nbytes: int, mtu: int = MTU) -> list[int]:
    """Split an application message into wire-sized packets."""
    if nbytes <= 0:
        return []
    full, rem = divmod(nbytes, mtu)
    out = [mtu] * full
    if rem:
        out.append(rem)
    return out
