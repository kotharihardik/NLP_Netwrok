"""Flow lifetime semantics -- shared by both assemblers, implemented by neither.

The two implementations exist to check each other, so they must agree on the
rules and nothing else.  Written down here so a disagreement is a bug in one of
them rather than an argument about what was meant.

  A flow is the set of packets sharing a canonical 5-tuple, ordered by time.
  The endpoint that sent the first packet is `a` (the initiator).  Direction is
  -1 for packets from `a` and +1 for packets toward it.

  A flow CLOSES and a new one begins when either:
    idle    the gap since the previous packet exceeds IDLE_TIMEOUT_S
    active  the packet would extend the flow beyond ACTIVE_TIMEOUT_S from its
            own first packet
  and all open flows close at end of capture with reason `eof`.

  The first MAX_PACKETS packets are retained as a sequence; counters cover the
  whole flow regardless, and `truncated` says whether anything was dropped.

Active timeout exists so a long-lived flow still produces records while it is
running -- a video stream that lasts an hour must not be invisible for an hour.
"""

IDLE_TIMEOUT_S = 15.0
ACTIVE_TIMEOUT_S = 120.0
MAX_PACKETS = 8192
