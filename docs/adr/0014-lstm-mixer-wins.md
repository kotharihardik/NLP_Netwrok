# 0014 — Mixer bake-off: an LSTM beats the SSM and attention in the same pipeline

**Status:** accepted — the LSTM mixer is the selected model on both corpora

## Context
ADR 0002 chose a hand-written state-space model (S4D) as the sequence mixer.
Its later ablations showed that letting *measured time* drive the memory hurt
accuracy, which left the SSM's case resting on streaming state. The classic
recurrent baseline, an LSTM, had never been tested in the same pipeline. "Why
not an LSTM?" is the first question a reviewer would ask.

## Decision
Add `--mixer lstm`: a unidirectional `nn.LSTM` dropped into the **same
block** as the SSM. Everything else is identical: tokens, FiLM context,
pooling, statistics stream, loss, sampler, augmentation, training budget,
split and seed. Any difference is therefore attributable to the mixer alone.

## Result (Bayes decision rule, paired on identical test flows)

| | CESNET acc | CESNET macro-F1 | MIRAGE acc | MIRAGE macro-F1 |
|---|---|---|---|---|
| **LSTM mixer** | **89.12%** | **85.94%** | **67.86%** | **62.55%** |
| SSM, packet-count step (previous selection) | 87.31% | 84.14% | 65.50% | 60.52% |
| best attention (RoPE over index / sinusoidal) | 86.49% | 82.83% | 65.23% | 60.47% |
| SSM, measured-Δt step (original design) | 85.63% | 82.28% | 64.19% | 59.20% |

- **LSTM minus best SSM on CESNET:** +1.81 points, 95% paired CI
  [+1.70, +1.91].
- **Selected on validation, not test:** CESNET 86.0% vs 83.9%; MIRAGE 76.4%
  vs 72.8%.

## Why this is believable, and its caveats
- **Capacity confound.** The LSTM has more parameters (CESNET 415k vs 319k;
  MIRAGE 234k vs 138k). Part of the gap may be size, not inductive bias. A
  size-matched comparison has not been run.
- **It is consistent with ADR 0002.** The winning SSM was the one that stepped
  per packet, i.e. behaved most like a classic RNN. The LSTM is the natural
  end of that line: gated memory indexed by packet order, with time read as an
  input feature.
- **The streaming argument survives.** An LSTM also streams one packet at a
  time with constant state: **2,564 bytes per flow**, smaller than the SSM's
  7,172 (`state_bytes()`, `tests/test_encoder.py::test_lstm_streaming_matches_batch`).
  The SSM's remaining advantage over the LSTM is parallel training over long
  sequences, which does not matter at ≤32 packets. Here the LSTM also
  trained about 3× faster.

## What the selected model does (CESNET)
- **Decision layer:** prior-corrected 89.1% accuracy; ECE 0.024 → 0.010;
  conformal coverage 90.9% with 1.12 labels per set on average; QoS rule
  5.7 wrong promotions per 1,000 flows vs 10.5 for argmax.
- **Robustness:** 50 ms jitter costs 1.3 points, 20% burst loss 9.9.

## What would change this
A size-matched SSM (or a smaller LSTM) closing the gap would make this a
capacity result, not a mixer result. The decisive experiment would be an
LSTM with the SSM's parameter count.
