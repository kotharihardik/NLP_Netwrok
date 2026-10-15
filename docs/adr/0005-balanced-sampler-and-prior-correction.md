# 0005 — The invariance assumption lives in the batch sampler; the class prior is added back at inference

**Status:** accepted

## Context
Supervised contrastive learning is only as good as the pairs it is shown. The
invariance wanted is "same application, different conditions → same
embedding". Real traffic is also heavily imbalanced: CESNET runs from 26.6%
"Other services" down to 0.2% Videoconferencing.

## Decision
**Sampler.** Every batch is a full *P classes × K capture-hours* block, one
flow per cell (`train/samplers.py`):

- each anchor has K−1 positives that share only the class;
- it has P−1 negatives per hour that share only the hour.

That states the causal assumption directly, with no extra loss term and no
hyperparameter. The batch size is fixed (an empty cell is filled from the
same class) because the compiled model is specialised to static shapes.

**Prior correction.** The sampler is class-balanced, so the classifier head
learns the *balanced* posterior. Bayes' rule converts it to the
natural-distribution one:

```
logits_natural = logits_balanced + log(prior)
```

`eval/metrics.prior_correction` applies `τ·log(prior)`. τ=0 keeps the
balanced rule (best macro-F1, protects rare classes). τ=1 is Bayes-optimal for
overall accuracy. τ is chosen on validation for whichever metric the
deployment cares about. This is post-hoc logit adjustment (Menon et al.,
ICLR 2021).

## Why not the alternatives
- **Class-weighted cross-entropy** (the earlier `--cb-beta`) changes
  gradient magnitudes during training, which interacts with Adam's
  per-parameter scaling. Its measured gain was +0.39 points, inside noise
  (ADR 0008). Prior correction is one line at inference and needs no
  retraining to move along the trade-off.
- **An adversarial or penalty term for invariance** (VREx, gradient reversal)
  adds a hyperparameter and a second objective to balance. On the old
  corpus, adding VREx on top of the sampler made condition leakage ~5× worse.

## Consequences
- The sampler's contribution is measured by the `shuffled` ablation arm
  (i.i.d. batches over the natural distribution).
- τ is swept on validation (0 to 1.5) and reported as a curve
  (`artifacts/figs/prior_tradeoff_cesnet.png`). On CESNET both metrics peaked
  at the same τ, so there was no trade-off to make. On MIRAGE, whose classes
  are only 5:1 imbalanced, the correction barely matters — which is what
  Bayes' rule predicts for a near-uniform prior.

## Result (CESNET, purged test split, 238k flows)

| decision rule | accuracy | macro-F1 |
|---|---|---|
| balanced head, τ = 0 | 83.00% | 76.56% |
| prior-corrected, τ = 1 (τ chosen on validation) | **85.63%** | **82.28%** |

Validation picked τ = 1 for *both* metrics, and test agreed. The less obvious
half is that **macro-F1 also rose**, by 5.7 points. Macro-F1 is not balanced
accuracy: it includes precision. The balanced head over-predicts rare
classes, which costs those classes precision. Adding the log-prior back
removes those false positives faster than it removes true positives.

**The sampler ablation, and a methodology trap it exposed.** Against i.i.d.
natural-distribution batches (`shuffled`), the raw-argmax table said the
balanced sampler *cost* 2.94 points. That comparison was invalid: the two arms
estimate different posteriors (balanced vs natural), so their raw argmaxes are
different decision rules. `scripts/ablate.py` now scores every arm under the
**natural-distribution Bayes rule**: τ = 1 for balanced-sampler arms (the
theoretical correction, not a value tuned on test), τ = 0 for natural-sampler
arms. Under that rule:

| sampler | accuracy | macro-F1 |
|---|---|---|
| class × hour balanced + prior correction | 85.63% | **82.28%** |
| i.i.d. natural batches | **85.94%** (+0.31) | 79.75% (−2.53) |

Accuracy is within 0.3 points. The balanced sampler buys **2.5 points of
macro-F1**, i.e. the rare classes. For a QoS system whose job is protecting
the rare latency-sensitive classes, that is the right side of the trade. The
general lesson for any ablation table: **compare decision rules, not raw
logits, when arms are trained under different class priors.**
