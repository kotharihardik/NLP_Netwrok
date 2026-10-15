# 0013 — Baselines: properly tuned trees match the neural model on accuracy

**Status:** accepted — this ADR corrects earlier claims in the README and
interview notes

## Context
The first GBDT baseline used sklearn defaults (learning rate 0.1, early
stopping with patience 10). On CESNET it stopped after **32 boosting rounds**
at 79.3%, and the docs reported "FlowPrism beats GBDT by 8 points".

Two checks showed that number was produced by an under-tuned baseline:
- **Without early stopping, the default GBDT diverged:** 43.4% after 300
  rounds.
- **With a lower learning rate, L2 regularisation, larger trees and more
  patience, it trained for 535 rounds and reached 88.1%.**

An interviewer who tunes XGBoost for five minutes would find this. A baseline
has to be *tuned* before it is allowed to lose.

## Decision — a baseline ladder, on identical features and splits
`scripts/baselines.py --ladder`:
- **Features:** statistics plus the flattened packet sequence (102
  features on CESNET, 85 on MIRAGE).
- **Splits:** purged temporal (CESNET) and held-out phone (MIRAGE), the same
  as the neural model.
- **Comparison:** each tree is compared with FlowPrism flow by flow, by
  paired bootstrap on the same test set.

| | CESNET acc | CESNET macro-F1 | MIRAGE acc | MIRAGE macro-F1 |
|---|---|---|---|---|
| majority class | 23.0% | 2.2% | 7.5% | 0.7% |
| logistic regression | 47.1% | 40.0% | 39.0% | 32.9% |
| random forest (300 trees) | 82.8% | 77.1% | **67.5%** | **62.2%** |
| **GBDT, tuned** (CESNET: 300k of 1.13M training flows) | **88.1%** | 83.4% | 65.8% | 59.9% |
| **FlowPrism** (selected model) | 87.3% | **84.1%** | 65.5% | 60.5% |

FlowPrism minus the best tree, paired 95% CI:
- CESNET: −0.82 [−0.96, −0.70] accuracy; +0.76 macro-F1.
- MIRAGE (vs random forest): −1.96 [−2.26, −1.65].

## Then the fair robustness and streaming tests
FlowPrism's robustness came from channel augmentation (ADR 0012), so the
trees were also trained **with the same augmentation**: the clean training
set plus two augmented copies, features recomputed from the augmented
packets. They were scored on the same impaired test flows
(`scripts/tree_robustness.py`, MIRAGE, 40k flows):

| accuracy under… | FlowPrism | RF | GBDT | **RF + aug** | **GBDT + aug** |
|---|---|---|---|---|---|
| clean | 65.2 | 67.5 | 65.8 | 68.3 | **68.8** |
| jitter σ = 50 ms | 62.5 | 61.6 | 56.3 | **65.9** | 65.8 |
| 10% burst loss | 56.5 | 47.3 | 47.0 | 54.7 | **58.1** |
| 20% burst loss | 49.0 | 35.2 | 35.4 | 45.7 | **50.3** |
| gaps ×0.25 | 56.0 | 54.2 | 46.3 | **61.2** | 60.5 |

And for early decisions, a random forest trained with the same prefix
augmentation (`scripts/tree_prefix.py`):

| packets seen | 4 | 8 | 16 | 32 |
|---|---|---|---|---|
| RF + aug + prefix | **37.7%** | **56.7%** | **64.0%** | **68.3%** |
| FlowPrism (streaming) | 32.4% | 49.2% | 60.8% | 65.2% |

## What this means
1. **Trees without augmentation collapse under impairment** (20% loss:
   35%). But *trees with the project's augmentation* are the most accurate
   and most robust models on MIRAGE. **The robustness came from the
   augmentation pipeline, and that pipeline is model-agnostic.** It is the
   most transferable thing this project built.
2. **At scale, the neural model reaches parity.** On 1.6M CESNET flows it is
   0.8 points behind the tuned GBDT on accuracy and 0.8 ahead on macro-F1.
   That gap has two caveats: the GBDT trained on a quarter of the data, and
   it has not yet been tried with augmentation on CESNET.
3. **What the neural model still uniquely offers:**
   - an **embedding**: k-NN open-set AUROC 0.80, and few-shot enrollment of a
     new class with no retraining;
   - **one model** that emits an updated decision at every packet with O(1)
     state;
   - **ONNX-exportable streaming**.

   These are deployment properties, not accuracy, and should be argued as
   such.
4. **The decision layer is model-agnostic too.** Prior correction,
   temperature scaling, conformal sets and the QoS rule only need class
   probabilities. They apply to the GBDT as well.

## What this changes
- The README and interview notes no longer claim the neural model beats
  trees. They report the ladder above.
- The recommended production stack, if accuracy were the only criterion:
  **tuned GBDT + this project's augmentation + the conformal QoS rule.**
  The SSM earns its place only where an embedding or a per-packet streaming
  decision is required.

## What would change this
GBDT with augmentation on CESNET (not run — the augmented training set would
be 3× 300k flows), and a neural model trained longer: CESNET validation was
still rising at the last epoch.
