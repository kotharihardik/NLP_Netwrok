"""Hashed timer wheel with rounds (Varghese & Lauck).

Expiring flows by scanning the table is O(n_flows) per tick, which is the thing
that stops a collector scaling.  A wheel makes insert and expiry O(1): each
entry lands in slot `(now + delay) / tick % n_slots` and records how many full
rotations it must survive first, so a wheel of 1024 quarter-second slots handles
any timeout at all without growing.

The `rounds` counter is what keeps it O(1) *and* unbounded -- the alternative,
a hierarchical cascade, moves entries between wheels on every rotation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class _Entry:
    key: object
    rounds: int
    deadline: float
    cancelled: bool = False


class TimerWheel:
    def __init__(self, tick_s: float = 0.25, n_slots: int = 1024):
        self.tick_s = tick_s
        self.n_slots = n_slots
        self.slots: list[list[_Entry]] = [[] for _ in range(n_slots)]
        self.now = 0.0
        self.cursor = 0
        self._by_key: dict[object, _Entry] = {}

    def schedule(self, key, delay_s: float, at: float | None = None) -> None:
        """(Re)schedule `key`, to fire `delay_s` after `at`.

        `at` is the TRUE current time (e.g. the packet timestamp that caused
        this call), not `self.now` -- which is quantized to the tick grid and
        can lag `at` by up to `tick_s`.  Computing the deadline from `self.now`
        instead of `at` was a real bug: a flow whose true idle gap was, say,
        14.96s against a 15.0s timeout could still get closed as "idle",
        because the wheel's lagging clock made its deadline up to `tick_s`
        early.  Ticks are computed from `self.now` (that's what the slot index
        has to be relative to) but the deadline stored -- and checked against
        on fire -- is the true one, so a lagging `now` can only delay a fire by
        an extra tick, never bring it forward.
        """
        old = self._by_key.get(key)
        if old is not None:
            old.cancelled = True
        at = self.now if at is None else at
        deadline = at + delay_s
        ticks = max(1, math.ceil((deadline - self.now) / self.tick_s))
        slot = (self.cursor + ticks) % self.n_slots
        e = _Entry(key, ticks // self.n_slots, deadline)
        self.slots[slot].append(e)
        self._by_key[key] = e

    def cancel(self, key) -> None:
        e = self._by_key.pop(key, None)
        if e is not None:
            e.cancelled = True

    def start(self, t0: float) -> None:
        """Anchor the clock.

        The wheel counts ticks, not absolute time, so it must be told where
        zero is.  pcap timestamps are epoch seconds; advancing to 1.7e9 from a
        default of 0.0 means stepping through seven billion empty ticks.
        """
        self.now = t0

    def advance(self, to_time: float):
        """Advance the clock, yielding keys whose timers fired."""
        if to_time - self.now > self.tick_s * self.n_slots * 4:
            # a jump this large cannot be a real inter-packet gap; treat it as a
            # re-anchor rather than grinding through the slots
            for key in list(self._by_key):
                self._by_key.pop(key).cancelled = True
            for b in self.slots:
                b.clear()
            self.now = to_time
            return
        while self.now + self.tick_s <= to_time:
            self.now += self.tick_s
            self.cursor = (self.cursor + 1) % self.n_slots
            bucket = self.slots[self.cursor]
            if not bucket:
                continue
            keep = []
            for e in bucket:
                if e.cancelled:
                    continue
                if e.rounds > 0:
                    e.rounds -= 1
                    keep.append(e)
                elif self.now < e.deadline:
                    # slot granularity landed us one tick early; wait one more
                    self.slots[(self.cursor + 1) % self.n_slots].append(e)
                else:
                    self._by_key.pop(e.key, None)
                    yield e.key
            self.slots[self.cursor] = keep

    def drain(self):
        """Fire everything still pending, for end-of-capture."""
        for bucket in self.slots:
            for e in bucket:
                if not e.cancelled:
                    self._by_key.pop(e.key, None)
                    yield e.key
            bucket.clear()

    def __len__(self) -> int:
        return len(self._by_key)
