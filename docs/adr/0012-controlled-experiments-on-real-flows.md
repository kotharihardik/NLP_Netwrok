# 0012 — Controlled experiments on real flows: perturbation curves and counterfactuals

**Status:** accepted (replaces the simulator's controlled condition grid)

## Context
The project's thesis is that the *network path* rewrites the timing a
classifier relies on. Testing that needs conditions you **set**, and no public
capture labels the RTT, jitter or loss it was recorded under. The first
version of the project built a packet simulator to get them, at the cost of
synthetic applications (ADR 0001).

## Decision
Take **real test flows** and apply impairments of known severity, using the
same physically grounded operators as training augmentation
(`train/augment.py`), each at fixed parameters (`eval/robustness.py`):

| impairment | levels | physical meaning |
|---|---|---|
| jitter | σ = 0, 2, 5, 10, 20, 50 ms | AR(1)-correlated queueing delay variation |
| burst loss | Gilbert-Elliott entry p = 0, 1, 3, 10, 20% | a lossy link; a lost packet's gap folds into its successor |
| rate | gaps ×0.25 … ×4 | a faster or slower bottleneck |

Context is **recomputed from the perturbed packets** (ADR 0004), so the FiLM
path sees the impaired path too. Without that, the test would be unfair to
FiLM.

**Counterfactuals** answer "what does the model actually use?" with a number
rather than a saliency map. Each one destroys one kind of information at
inference and measures the accuracy lost:

| counterfactual | what it destroys |
|---|---|
| `zero_timing` | all gaps → 0 |
| `shuffle_timing` | gaps permuted within the flow (their distribution survives, their order does not) |
| `constant_size` | every size → the flow's mean |
| `shuffle_order` | packets permuted, each with its own gap |
| `flip_direction` | client ↔ server |

## Consequences
- Robustness curves run on MIRAGE (µs clock). CESNET's millisecond clock
  already destroys sub-millisecond structure.
- On CESNET the statistics stream describes the finished flow and cannot be
  recomputed from 30 packets, so it is left intact. Counterfactuals are
  therefore also run on the sequence-only model, where every input is
  perturbed consistently.
- These are *plausible* impairments, not measured ones. A real link's
  jitter/loss process may differ, and a model trained with the same operators
  as augmentation has seen their family before. The comparison of interest is
  therefore between models (FiLM vs none, augmentation vs none) on the same
  curve, not the absolute numbers.

## Result — CESNET main model (flow-end; 40k random test flows)

**Counterfactuals.** Accuracy after replacing one kind of information. The
two *swap* rows are the clean measurement: the values inserted come from
another real flow, so they are in-distribution, just wrong for this flow.
"All gaps → 0" also destroys timing, but it makes the observed duration 0 and
the throughput estimate infinite — an input never seen in training — so its
drop mixes lost information with an out-of-distribution input.

| intervention | MIRAGE (µs clock, sequence only) | CESNET (ms clock, + whole-flow stats) |
|---|---|---|
| none | 63.9% | 82.9% |
| **timing from another flow** | 47.3% (**−16.6**) | 77.4% (**−5.5**) |
| **sizes from another flow** | 35.1% (−28.8) | 46.8% (−36.1) |
| gaps shuffled within the flow | 39.3% | 77.5% |
| packets shuffled (gap travels with packet) | 41.1% | 71.1% |
| all gaps → 0 (OOD) | 7.6% | 72.4% |
| all sizes → flow mean (OOD) | 6.4% | 39.5% |
| direction flipped (OOD) | 6.5% | 48.2% |

**Timing is worth ~3× more on the µs clock (−16.6) than on the ms clock
(−5.5)** — and on CESNET the whole-flow statistics also back up the sequence.
That is the strongest single piece of evidence in the project for "treat the
gap as time": where the clock can carry timing, the model uses it heavily.
Sizes are the largest single signal on both corpora. The OOD rows are near
chance on MIRAGE, because the sequence-only model has no second source to
fall back on. CESNET's statistics stream does.

**Impairment curves** (CESNET, for reference — the timing claims are tested
on MIRAGE's µs clock below):

| impairment | levels → accuracy |
|---|---|
| jitter σ | 0: 82.9 · 5 ms: 82.8 · 20 ms: 81.8 · 50 ms: 79.9 |
| burst loss | 0: 82.9 · 3%: 81.9 · 10%: 79.9 · 20%: 77.5 |
| gap scale | ×0.25: 80.8 · ×1: 82.9 · ×4: 81.3 |

## A test I removed, and why
The first version also "added a constant propagation delay" by adding it to
the first gap. At +200 ms accuracy fell 9.2 points, which looked alarming. It
was not a network effect. A constant delay shifts every arrival equally, so it
**never appears in inter-arrival times at all**: the observer's clock starts
at the first packet, and the first gap is 0 by definition. The test was
measuring an *out-of-distribution first gap* (always 0 in training). The fix
was to delete the test, not to add augmentation for it. It is kept in the code
as `first_gap`, clearly labelled as not an impairment.

## Result — augmentation, both corpora

| accuracy under… | CESNET with aug | CESNET no aug | MIRAGE with aug | MIRAGE no aug |
|---|---|---|---|---|
| no impairment | 82.9 | 84.0 | 63.9 | 61.3 |
| jitter σ = 50 ms | 79.9 | **58.0** | 60.2 | **34.8** |
| 20% burst loss | 77.5 | 68.8 | 51.4 | **37.8** |
| gaps ×0.25 | 80.8 | 59.2 | 52.6 | **20.2** |

Without augmentation, the models collapse under impairment they would meet
on any other network. This is the component's real justification, far larger
than its 0.74-point clean cost on CESNET. FiLM, by contrast, does not change
these curves measurably: the `ctx_none` MIRAGE curve is within ~1 point of
the full model at every level.
