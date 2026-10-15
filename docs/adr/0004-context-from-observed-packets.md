# 0004 — Context is estimated passively, from the observed packets only, with validity bits

**Status:** accepted (revised: whole-flow totals removed, 8-packet window added)

## Context
A passive observer of encrypted traffic has no RTT ground truth: QUIC's ACKs
are inside the encrypted payload, loss is invisible without sequence numbers,
and jitter has to be inferred from arrival times. The first version also read
whole-flow totals (bytes, duration) from exporter metadata into the context,
which caused two real problems:

1. **Augmentation broke the context.** An augmented sequence (jitter, loss,
   crop) was paired with a context describing the *original*, unaugmented
   flow, so FiLM was taught an inconsistent mapping.
2. **Streaming was impossible to do honestly.** At packet 5 of a live flow,
   "total duration" does not exist yet.

## Decision
- **Everything comes from the packets the model is shown.** The 17 context
  fields are: handshake RTT, request/response RTT min/median/spread (behind a
  quiet-period filter — on a bidirectional CBR flow, naive pairing returns
  the tick interval), IPDV per direction, throughput per direction, burst
  duty-cycle/rate/size, gap dispersion and tail, byte/packet ratios, count,
  duration.
- **Every optional field carries a validity bit.** An unmeasurable field is 0
  *and* masked, and the encoder consumes `[value·mask, mask]`, so "no RTT
  reading" is a different input from "RTT of 0".
- **The estimate uses the first 8 packets, then is frozen.** That is the
  handshake and first exchange, where path estimates are cleanest. More
  importantly it is a rule a streaming server can follow exactly: buffer ≤8
  packets, estimate, replay, then O(1) per packet (ADR 0006).
- **Two implementations.** `features/extract.py` is a readable NumPy
  reference, one flow at a time. `features/batched.py` computes the same
  fields for a padded batch on the GPU. `tests/test_features.py` checks every
  field of both on 400 random flows, covering the quiet-period filter,
  NumPy's even-count median and linearly interpolated percentiles.
- **Heavy-tailed fields are log1p'd before standardisation**, which is
  computed over measured values only.

## Consequences
- Context is recomputed per batch after augmentation, so it is always
  consistent with the packets the model sees. The same holds for robustness
  and counterfactual tests, which is what makes those tests fair to FiLM.
- The estimators are honestly weak (a timing-only RTT estimate is an upper
  bound that includes server think-time). The validity mask means the model
  is told how weak each estimate is, rather than being fed an imputed number.

## What would change this
A vantage point that sees the QUIC spin bit (RFC 9000 §17.4) could sample RTT
directly on a fraction of connections. It is not implemented because neither
corpus exposes it.
