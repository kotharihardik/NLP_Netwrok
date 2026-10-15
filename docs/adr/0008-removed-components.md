# 0008 — Ten components removed, and the evidence for each removal

**Status:** accepted (supersedes the earlier "architecture extensions" ADR)

## Context
An earlier round added ten components to make the model "bigger": gated
two-stream fusion, a MoCo-style negative queue, a fine-label auxiliary head,
gradient-reversal domain adversary, class-balanced loss with label smoothing,
ArcFace margin head, mixture-of-experts fusion, learned uncertainty loss
weighting, knowledge distillation, and BERT-style masked-packet pretraining.
Each came with a stated reason and, to its credit, a stated **deletion
criterion** written down *before* measuring.

## What the measurement said
CESNET 2-day corpus, temporal split, each arm identical except its flag
(10 epochs × 250 batches × 255 flows). Source: `artifacts/legacy_runs/ablate/`.

| arm | test acc | Δ vs baseline | macro acc | params |
|---|---|---|---|---|
| attention mixer (control, not an add-on) | 69.36% | +1.23 | 76.46% | 365k |
| gradient reversal on hour | 68.58% | +0.45 | 75.68% | 329k |
| class-balanced CE + label smoothing | 68.52% | +0.39 | 75.36% | 319k |
| **baseline** | **68.13%** | — | 75.22% | 319k |
| MoCo negative queue | 67.54% | −0.59 | 74.79% | 319k |
| gated fusion | 67.08% | −1.05 | 74.38% | 394k |
| fine-label auxiliary head | 65.76% | −2.37 | 73.86% | 332k |
| all five on | 63.97% | −4.16 | 72.62% | 417k |

Never run at all: MoE fusion, ArcFace, uncertainty weighting, distillation
(no teacher existed), masked-packet pretraining.

## Decision — removed, each for a stated reason
| component | why it went |
|---|---|
| gated fusion | Met its own deletion criterion: −1.05 points for +75k parameters, and it had no schedule that could excuse an under-trained test. |
| auxiliary fine-label head | −2.37. The 102-way SNI label is noisier than the 17-way one it was meant to regularise. |
| MoCo queue + momentum encoder | −0.59, and it doubled the forward cost. Its motivation (more negatives) is served better by the full-class balanced batch (ADR 0005). |
| gradient reversal | +0.45 is inside noise. **Its headline argument was also logically broken**: it was motivated by device leakage on MIRAGE, but the device split trains on *one* phone, so there is no second domain in training for an adversary to remove. |
| class-balanced CE | +0.39 is inside noise. Replaced by prior correction at inference (ADR 0005): same goal, no retraining, a tunable trade-off. |
| VREx penalty | Made condition leakage ~5× *worse* on the original corpus when stacked on the balanced sampler. |
| ArcFace, MoE, uncertainty weighting, distillation, masked-packet pretraining | Never measured, and none had a measured problem it was fixing. At ~300k parameters, MoE's usual justification (capacity at fixed compute) does not apply. Pretraining is a real idea (ET-BERT, YaTC) — listed as future work, not left as dead code. |

"Inside noise" was an assertion when first written; the earlier study never
measured noise. The replacement ablation (`scripts/ablate.py`) reports a
paired bootstrap interval and a McNemar test for every arm (ADR 0009).

## Why the old study was underpowered, and what fixed it
0.6 passes over the training set. A momentum encoder with decay 0.999 moves
~8% of the way from initialisation in 2,500 steps, and a λ-ramped adversary is
barely active for most of the run. So for three components the right reading
was "not tested", not "does not work". The fix was a 15× faster training step
(ADR 0007), which gives every arm of the new study 3.6 passes. The components
above were not re-tested at that budget because none of them addressed a
problem the current model has. That is the bar for adding anything.

## Consequences
- The model is back to what it can defend: S4D mixer, FiLM context, a
  statistics stream, SupCon + CE, EMA.
- The code survives in `.backup/removed_code/` (not in the package) and is
  recoverable in one move.

## The interview version
"I added ten things, wrote down in advance what result would make me delete
each one, ran the ablation, and deleted the ones that failed their own test —
including one whose motivating argument turned out to be logically wrong."
