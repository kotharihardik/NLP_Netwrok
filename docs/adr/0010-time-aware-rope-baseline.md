# 0010 — A fair baseline: attention with rotary embeddings over real arrival time

**Status:** accepted

## Context
The SSM-vs-attention comparison was unfair in the attention's disfavour:

- the SSM discretises by the **measured** gap, so it knows real elapsed time;
- the attention baseline got positions the NLP way: packet index 0, 1, 2 …
  through an absolute sinusoidal embedding.

Any gap between them was being credited to the *mixer* when part of it could
come from the *time information*.

## Decision
The attention mixer (`models/rope.py`) supports three position encodings, so
the comparison can be decomposed:

| `--attn-pos` | position signal | question it answers |
|---|---|---|
| `sinusoidal` | absolute index, added to the input | the old baseline |
| `rope_index` | rotary, over packet index | does *rotary* help? |
| `rope_time` | rotary, over arrival time in seconds | does *time* help? |

**Rotary position embeddings** (RoPE, Su et al. 2021) rotate each query/key
pair by an angle proportional to position. The attention score between
packets m and n then depends only on `pos_m − pos_n`. With arrival time as
the position, the score depends on the **real elapsed time between the two
packets**, which is the attention analogue of the SSM's Δt discretisation.

A direct consequence is tested in `tests/test_rope.py`: a constant
propagation delay added to every timestamp **cannot change any attention
score**.

Frequencies: 8 per head, with periods log-spaced from **10 ms to 100 s**. This
is the same geometric ladder standard RoPE uses over token indices, in
seconds instead of positions.

## A finding while building it (why 10 ms and not 1 ms)
The first version used a 1 ms shortest period, and a test failed. Two
independent reasons, both worth knowing:

1. **Aliasing.** CESNET timestamps are whole milliseconds. A 1 ms-period
   channel sees phase `2π·k` for every packet — a constant. Periods must sit
   well above the exporter clock's Nyquist limit (2 ms).
2. **Float32 phase resolution.** The angle is ω·t in float32. At t = 300 s a
   float32 resolves ~30 µs, which is 3% of a 1 ms period: that channel's
   phase is noise for long flows. At 10 ms it is 0.3%.

## Result (CESNET, Bayes decision rule, 238k test flows)

| mixer / position signal | accuracy | macro-F1 |
|---|---|---|
| **SSM, uniform step** (packet-count clock) | **87.31%** | **84.14%** |
| attention, **RoPE over packet index** | 86.49% | 82.83% |
| SSM, ZOH by measured Δt (original) | 85.63% | 82.28% |
| attention, RoPE over arrival time | 85.43% | 81.44% |
| attention, sinusoidal index | 84.98% | 80.85% |

Three findings:
1. **Rotary beats sinusoidal:** +1.51 points (index RoPE vs index
   sinusoidal). Relative position is what matters in a flow, not absolute
   slot number.
2. **Index beats time — again.** RoPE over arrival time is 1.06 points below
   RoPE over index. That is the *same* result as the SSM ablation (uniform
   step +1.67 over measured Δt, ADR 0002), reproduced by an independent
   mechanism. On CESNET's millisecond clock, "which packet" is a better
   position than "when", in both architectures.
3. **The SSM still wins.** The best SSM beats the best attention by 0.82
   points, and it is the only mixer with constant per-flow memory for
   streaming.

This reverses the earlier study's "attention beats the SSM by 1.2 points",
which was measured at 0.6 passes over the data (ADR 0008). An
under-trained comparison of two different inductive biases is not a verdict.

**MIRAGE** (microsecond clock, held-out phone, Bayes rule):

| attention position signal | accuracy |
|---|---|
| sinusoidal index | 65.23% |
| RoPE over index | 65.17% |
| RoPE over arrival time | 63.98% (−1.2 vs index) |

Index beats time here too, so the prediction in "What would change this"
(time helps once the clock is good enough) **did not hold**. Together with the
SSM result, the consistent reading across both corpora and both
architectures: arrival time is valuable as an input, not as the coordinate
system the mixer organises memory or attention by. On MIRAGE, rotary and
sinusoidal index encodings tie; the best SSM (packet-count clock, 65.50%) and
the best attention (65.23%) are within 0.3 points, inside seed-to-seed noise.
The SSM keeps the streaming argument.

## What would change this
If `rope_time` beats `rope_index` on MIRAGE (µs clock) but not on CESNET
(ms clock), that is itself the finding: time helps exactly when the clock is
good enough to carry it.
