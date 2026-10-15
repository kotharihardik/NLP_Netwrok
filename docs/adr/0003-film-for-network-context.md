# 0003 — Network context enters through FiLM, never concatenated into the head

**Status:** accepted — the measured benefit is real but small (see Result)

## Context
The literal reading of "combine flow features with RTT/jitter" is to append
the network measurements to the feature vector and train a classifier. That
gives the classifier a direct path from "this path is slow" to "therefore this
is video". In any single-vantage dataset the path is correlated with the
label, so the model can score well by learning the *path*. It then fails the
moment it is deployed somewhere else.

## Decision
A small MLP encodes the context estimate (ADR 0004). It produces per-layer
FiLM parameters `(γ, β)` that modulate each mixer block's normalised input:
`h ← h·(1+γ) + β`. The context never reaches the pooled embedding or the
classifier head. The intent is that the trunk can *re-normalise* the packet
sequence by what the path did, rather than read the path as evidence.

- **FiLM layers are zero-initialised.** At step 0 the model is exactly the
  unconditioned model (`tests/test_encoder.py::test_film_starts_as_identity`).
  It uses context only if doing so lowers the loss; the architecture cannot
  impose a dependence the data does not support.
- **Three `context_mode`s exist so the claim can be tested:** `film`,
  `concat` (the naive version) and `none`.

## Consequences
- The invariance claim is checked two ways:
  - the **ablation**: accuracy with FiLM vs concat vs none, paired tests on
    the same flows;
  - the **domain probe**: can a linear classifier recover the capture hour or
    device from the frozen embedding?
- The context is a pure function of the observed packets (ADR 0004). An
  augmented or perturbed flow therefore comes with a context that describes
  *that* flow, which is what FiLM needs to learn anything meaningful.

## Result (CESNET, 238,418 test flows, paired against the full model)

| context mode | accuracy | Δ vs FiLM, 95% paired CI | McNemar p | macro-F1 |
|---|---|---|---|---|
| **FiLM** (full model) | **83.00%** | — | — | 76.57% |
| concatenated at the head | 82.82% | −0.18 [−0.29, −0.07] | 0.0014 | **76.83%** |
| none | 82.43% | −0.57 [−0.68, −0.46] | 2.7e-24 | 76.08% |

Three honest readings:
1. **Context helps, a little.** Removing it costs 0.57 points, and the
   interval is far from zero, so the effect is real. It is also small next
   to what the packets themselves carry (ADR 0012: sizes alone are worth
   ~36 points).
2. **How it is injected matters even less.** FiLM beats concatenation by 0.18
   points of accuracy, and the difference is real (p = 0.0014), but
   concatenation is slightly *better* on macro-F1. On in-distribution
   accuracy, FiLM's advantage is marginal.
3. **The case for FiLM was never mainly accuracy.** It was *leakage*: what the
   embedding still knows about the capture condition. On CESNET a linear
   probe cannot recover the capture hour from the FiLM model's embedding
   (−0.1 points vs chance), so there is nothing left to separate the modes
   on. The MIRAGE device probe (FiLM vs no context) is the test that
   can. It recovers the phone at **+4.1 points above chance with FiLM and
   +4.1 without it**. So FiLM does *not* reduce device leakage. The accuracy
   gain (+0.48 CESNET, +0.60 MIRAGE — the latter within seed noise of ±0.39)
   is the whole measured benefit.

This is reported as found. The component stays because it costs 31k
parameters, it is the only mode that keeps the path out of the classifier's
direct view, and it measurably does not hurt. The claim is now the measured
one — "+0.57 over no context, +0.18 over concat" — not a stronger one.

## What would change this
If FiLM is not measurably better than `none`, the conditioning mechanism is
not what makes the model work. The honest conclusion is then that it costs
~31k parameters for nothing on this data. It should be reported that way
rather than kept as a talking point.
