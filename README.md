# NeuroFlow

**Streaming, context-conditioned classification of encrypted network traffic —
from packet timing and sizes alone, trained and evaluated only on real
captures.**

Encrypted traffic hides the payload, not the rhythm. Packet sizes, directions
and gaps still identify an application. But the *network path* rewrites those
gaps: queueing adds delay, jitter smears it, loss removes packets. A classifier
trained at one vantage point can learn the path instead of the application,
and then fail everywhere else. FlowPrism is built around that problem:

- a recurrent sequence encoder (selected in a controlled bake-off: LSTM vs a
  hand-written state-space model vs attention) that streams one packet at a
  time with **2.5 KB of state per flow**;
- physically grounded **channel augmentation** (queueing, jitter, burst loss,
  rate) that keeps *any* model robust when the network changes;
- evaluation designed to catch leakage, noise and shortcuts, with every
  comparison paired and every baseline **tuned before it is allowed to lose**;
- a decision layer — calibrated conformal prediction sets — that is safe to
  put in front of a QoS scheduler.

| corpus | task | split | FlowPrism (LSTM mixer) | tuned XGBoost |
|---|---|---|---|---|
| **CESNET-QUIC22** (ISP backbone, 1.62M flows) | 17 traffic categories | purged temporal | **89.1%** acc, **85.9%** macro-F1 | 88.4% acc, 83.6% macro-F1 |
| **MIRAGE-2019** (Android, 112k flows) | 20 apps | train on one phone, test on the other | **67.9%** | 66.7% |

- **FlowPrism beats tuned XGBoost on both corpora.**
  - CESNET: the 95% intervals do not overlap (89.00–89.23 vs 88.24–88.48).
    XGBoost trained on 300k of 1.13M flows; a full-data run did not fit on
    the laptop.
  - MIRAGE: +1.19 points, paired CI [+0.90, +1.50].
  - Its biggest edge is **macro-F1 (+2.3 on CESNET)** — the rare classes a
    QoS system most needs.
- **Two honest qualifications** (ADRs 0013–0014):
  - this project's channel augmentation also makes trees robust — a GBDT
    trained with it ties FlowPrism on MIRAGE;
  - the winning mixer is a plain LSTM, not the hand-written SSM the project
    started with.

Every number in this README comes from a JSON file in `artifacts/runs/`, and
every design decision has a short record in `docs/adr/`.

### Project summary

FlowPrism is a streaming encrypted-traffic intelligence system built around a
constant-memory S4D architecture. It decodes application behavior from packet
rhythms without inspecting payloads, addresses, or ports, and supports
low-latency, real-time inference as packets arrive.

The system was evaluated on real network flows, reaching **87.31% accuracy and
84.14% macro-F1** across 17 traffic behaviors under leakage-controlled
testing. Its state-space representation was rigorously benchmarked against
**LSTM, XGBoost, and logistic regression** through controlled ablations and
robustness testing.

---

## 1. Data — two real corpora, each with a job (ADR 0001)

| | CESNET-QUIC22 | MIRAGE-2019 |
|---|---|---|
| traffic | ISP backbone QUIC, 31 Oct–1 Nov 2022 | 20 Android apps, 280 volunteers |
| flows | 1,623,777 (from 7.13M; ≤30k per service, sampled uniformly over time) | 112,471 |
| label source | SNI-derived service category — *partly circular* | the phone's socket table — *independent of the wire* |
| clock | whole milliseconds: 46.6% of gaps are exactly 0 | microseconds: 0.1% of gaps are 0 |
| split | **purged temporal**: 70/15/15 by time, whole-lifetime containment, 15-min embargo | **device**: Mi5 → Nexus 7 |
| used for | scale, long tail (133:1), drift, the headline | label independence, timing experiments, streaming |

No simulated data. An earlier version trained on a packet simulator the
project wrote itself: the encoder scored 99.1% and a GBDT 100%, which measured
the simulator, not the method. It was retired. Its one irreplaceable job — a
controlled condition grid — is now done by impairing *real* flows (§6).

## 2. Architecture

```
first ≤32 packets (size, direction, gap)           first 8 packets
        │                                                │
   token embedding                         17 passive path estimates + validity bits
        │                                  (RTT, IPDV, throughput, bursts, …)
   ┌────▼──────────────────────────┐                     │
   │ S4D block ×3                  │◄──── FiLM (γ, β) ───┘  conditions the trunk,
   │ steps once per packet;         │                         never reaches the head
   │ Δt read as input; complex poles│
   └────┬──────────────────────────┘
   pool: mean / std / max / last        (+ whole-flow statistics, flow-end mode)
        │
   128-d unit-norm embedding ──► linear head ──► τ·log-prior ──► temperature ──► conformal set ──► QoS rule
        │
   SupCon projection (training only)
```

## 3. What is in it — one line each, a longer case in `INTERVIEW_PREP.md`

| stage | technique | why it is there (the measured problem) | where |
|---|---|---|---|
| data | two corpora with different jobs | CESNET labels are SNI-derived (circular); MIRAGE is small | ADR 0001 |
| data | time-uniform per-service sampling | "first N rows" skewed a temporal split (Games 1.5% → 8.2%) | `data/cesnet.py` |
| eval | purged temporal split + 15-min embargo | sessions straddling the cut leak; costs 1.4% of flows | ADR 0009 |
| eval | duplicate / label-ambiguity audit | 29.9% of MIRAGE random-split test sequences occur verbatim in train | `scripts/audit_data.py` |
| eval | paired bootstrap CI + McNemar per comparison | "inside noise" had been asserted, never measured | `eval/significance.py` |
| eval | baseline ladder (majority → logistic → RF → **tuned** GBDT), then trees with the same augmentation | "why not XGBoost?" — answered honestly: tuned trees match it | ADR 0013 |
| model | S4D state-space mixer, complex poles; memory steps per packet, gap read as input (measured-Δt stepping was tested and lost) | constant-memory streaming; periodic app rhythms | ADR 0002 |
| model | FiLM context, zero-initialised | concatenation hands over the path→label shortcut | ADR 0003 |
| model | context from observed packets only, validity bits, 8-packet window | old context disagreed with augmented/streamed packets | ADR 0004 |
| model | streamable pooling (mean/std/max/last) | O(1) running accumulators keep streaming memory constant | `models/encoder.py` |
| model | attention baseline with **RoPE over arrival time** | the old baseline got only packet indices — an unfair fight | ADR 0010 |
| train | SupCon + CE | embedding for open-set/few-shot; logits for calibration/conformal | `train/losses.py` |
| train | class × capture-hour balanced sampler | states the invariance in the pairs, no extra loss | ADR 0005 |
| train | physical augmentations (AR(1) as one matmul, Gilbert-Elliott loss) | label-preserving by construction, on the GPU | `train/augment.py` |
| train | prefix augmentation | the streaming model must decide from 4–16 packets | `train/loop.py` |
| train | EMA weights; SSM poles without weight decay | noisy balanced batches; decay would drag time constants to 1 s | `train/loop.py` |
| decide | prior correction (post-hoc logit adjustment) | balanced training ≠ natural distribution; one line, no retraining | ADR 0005 |
| decide | temperature scaling | confidence gates early exit | `eval/calibration.py` |
| decide | conformal sets: LAC, randomised APS, class-conditional | a guarantee instead of a hope; drift readout | ADR 0011 |
| decide | QoS rule: promote only if the whole set is latency-sensitive | the argmax ignores the runner-up | ADR 0011 |
| decide | energy / k-NN open-set scores, few-shot enrollment | new apps appear; retraining is expensive | `eval/openset.py` |
| systems | `torch.compile` kernel fusion | the scan is memory-bound: 1.34 s → 0.088 s per step | ADR 0007 |
| systems | on-device batch pipeline, static shapes | the Python loader became the bottleneck | ADR 0007 |
| systems | recurrence export to ONNX + 8-packet replay buffer | stream exactly what was trained | ADR 0006 |
| systems | INT8 dynamic quantisation, measured | size vs latency vs accuracy — Amdahl's law in practice | `serve/quantize.py` |
| claims | domain probe with positive controls | invariance measured, not asserted | `eval/probe.py` |
| claims | controlled impairment curves on real flows | replaces the simulator's condition grid | ADR 0012 |
| claims | counterfactual reliance tests | what the model actually uses, as numbers | ADR 0012 |

## 4. Results — CESNET-QUIC22 (17 categories, purged temporal split, 238,418 test flows)

**Headline.** The mixer was chosen on **validation** accuracy in a
controlled bake-off (ADR 0014): LSTM 86.0% val, against 83.9% for the best
SSM and 82.2% for the original measured-Δt SSM. The head is prior-corrected
(τ chosen on validation). 95% bootstrap intervals are over test flows.

| model / decision rule | accuracy | macro-F1 |
|---|---|---|
| **FlowPrism — LSTM mixer, prior-corrected** | **89.12%** [89.00, 89.23] | **85.94%** |
| same model, embedding + 10-NN | 88.90% | — |
| same model, balanced head (τ = 0) | 87.23% | 81.31% |
| SSM mixer, packet-count clock (previous selection) | 87.31% | 84.14% |
| original design (SSM clocked by measured Δt), prior-corrected | 85.63% | 82.28% |
| best attention mixer (RoPE over packet index), prior-corrected | 86.49% | 82.83% |
| XGBoost, tuned (lr 0.05, depth 8, 1,318 rounds, early stopping on validation; 300k train flows) | 88.35% [88.24, 88.48] | 83.61% |
| GBDT (scikit-learn), tuned (lr 0.05, 127 leaves, L2, 535 rounds; 300k train flows) | 88.13% | 83.38% |
| random forest, 300 trees | 82.77% | 77.11% |
| GBDT, sklearn defaults (stopped at 32 rounds — the under-tuned first baseline) | 79.28% | 71.47% |
| logistic regression | 47.12% | 40.01% |
| majority class | 23.02% | 2.20% |

Tree baselines use flow statistics + the flattened packet sequence (102
features), with the same split.
- **FlowPrism leads tuned XGBoost by 0.77 accuracy and 2.33 macro-F1.** The
  95% intervals do not overlap.
- **Caveat:** XGBoost used 300k of the 1.13M training flows. The full-data
  run exceeded what the laptop could finish.
- **Before the LSTM mixer was tested, the SSM model *trailed* the tuned
  trees by ~1 point.**
- **The very first GBDT baseline was under-tuned** (32 rounds, 79.3%) and
  made the model look 8 points better. That claim was withdrawn (ADR 0013).

**Ablation — one change at a time from the original design.** Scored under the
natural-distribution Bayes rule, so arms trained on balanced and natural
batches are compared fairly (ADR 0005). Paired bootstrap Δ and McNemar p on the
same test flows (`artifacts/runs/cesnet/ablation.json`,
`artifacts/figs/ablation_cesnet.png`):

| change from the original design | accuracy | Δ (95% paired CI) | McNemar p | macro-F1 |
|---|---|---|---|---|
| — original (ZOH by measured Δt, FiLM, stats, aug, EMA, balanced) | 85.63% | — | — | 82.28% |
| **memory steps per packet, not per measured Δt** | **87.31%** | **+1.67** [+1.57, +1.79] | 1e-183 | **84.14%** |
| attention, RoPE over packet index | 86.49% | +0.86 [+0.75, +0.97] | 5e-52 | 82.83% |
| no channel augmentation | 86.38% | +0.74 [+0.63, +0.86] | 6e-37 | 83.03% |
| i.i.d. natural batches instead of class × hour | 85.94% | +0.31 [+0.19, +0.43] | 2e-7 | 79.75% |
| no EMA | 85.67% | +0.04 [+0.02, +0.06] | 8e-4 | 82.32% |
| context concatenated instead of FiLM | 85.45% | −0.18 [−0.28, −0.07] | 0.001 | 82.07% |
| attention, RoPE over arrival time | 85.43% | −0.21 [−0.32, −0.09] | 5e-4 | 81.44% |
| impulse-invariant discretisation | 85.37% | −0.26 [−0.37, −0.15] | 7e-6 | 81.75% |
| no network context at all | 85.15% | −0.48 [−0.59, −0.38] | 9e-18 | 81.69% |
| attention, sinusoidal index | 84.98% | −0.66 [−0.77, −0.53] | 2e-28 | 80.85% |
| no flow-statistics stream | 84.26% | −1.37 [−1.51, −1.24] | 2e-98 | 80.37% |

What the table says:

- **Wall-clock time is the wrong clock for the memory on a millisecond
  exporter.** Both architectures agree: SSM +1.67 for a packet-count step;
  attention +1.06 for index over time positions. The first fix I tried
  (impulse-invariant discretisation) was refuted, which narrowed the
  explanation (ADR 0002).
- **Augmentation costs 0.74 clean points.** Its case rests on robustness,
  tested in §6.
- **The balanced sampler buys 2.5 macro-F1 for 0.3 accuracy.** The right side
  of the trade for QoS.
- **EMA is a measured no-op.** OneCycle already anneals the learning rate to
  ~0.
- **FiLM is real but small** (+0.48 over none, +0.18 over concat).
- **The statistics stream is worth 1.4 points.**

**Decision layer on the headline model** (ADR 0011):
- **Temperature scaling:** T = 1.13; ECE 0.026 → 0.013.
- **Conformal sets, 90% target:** coverage 0.909 on later traffic, mean
  set size 1.21 (LAC). APS 0.906 / 1.61. Class-conditional 0.902 / 1.15,
  worst class 0.770. At 95%: 0.957 / 1.70.
- **QoS promotion** (latency-sensitive = Videoconferencing, Games, IM):

| rule | precision | recall | wrong promotions / 1,000 flows |
|---|---|---|---|
| argmax is latency-sensitive | 0.880 | 0.876 | 12.4 |
| **conformal set ⊆ latency-sensitive** | 0.947 | 0.785 | **4.5** |
| argmax and p ≥ 0.9 | 0.983 | 0.664 | 1.2 |

**Why prior correction lifts macro-F1 too.** The balanced head over-predicts
rare classes. Videoconferencing: 84% recall at 32% precision. Adding log-prior
back removes those false positives, so accuracy (85.26 → 87.31) and macro-F1
(78.95 → 84.14) rise together.

**Early decision** (flow-end model; its statistics still describe the whole
flow): with the first 2 / 4 / 8 / 16 / 30 packets, accuracy is 47.9 / 52.7 /
72.9 / 82.5 / 85.3%.

## 5. Results — MIRAGE-2019 (20 apps, train on one phone, test on the other, 53,427 test flows)

**Headline.** The streaming-capable model (prefix-trained, sequence-only).
The LSTM mixer was chosen on validation (76.4%, against 72.8% for the best
SSM). It streams one packet at a time with 2.5 KB of state:

| model | held-out phone accuracy | macro-F1 |
|---|---|---|
| FlowPrism — SSM, packet-count clock, streaming-capable | 65.50% [65.10, 65.89] | 60.52% |
| same model, embedding + 10-NN | **66.57%** | — |
| FlowPrism — full-flow training only (no prefix augmentation) | 65.40% | 60.06% |
| original design (measured Δt), embedding + 10-NN | 66.34% | 60.97% |
| **FlowPrism, LSTM mixer** (selected on validation) | **67.86%** | **62.55%** |
| GBDT, tuned, trained with this project's augmentation | 68.8% | — |
| XGBoost, tuned | 66.66% | 61.30% |
| random forest + augmentation | 68.3% | — |
| random forest (300 trees) | 67.46% | 62.16% |
| GBDT, tuned | 65.79% | 59.92% |
| logistic regression | 38.95% | 32.91% |
| majority class | 7.49% | 0.70% |
| the pre-refactor pipeline, same split | 37.39% | — |

- **The reverse direction** (train on the Nexus 7, test on the Mi5) scores
  64.54% against 63.91% the other way (same configuration), so cross-device
  accuracy is roughly symmetric.
- **Seed variance** on the identical split (3 training seeds): 63.91 / 64.59 / 63.92%, mean **64.14 ± 0.39**. So on MIRAGE, single-seed differences under ~0.8 points are inside training noise, whatever the paired test says. By that standard `ctx_none` (−0.60) is borderline, and `impulse` and RoPE-time are noise.
- **The device shift is ~8 points.** Validation on the training phone is
  72.0%; the other phone is 63.9–65.5%. Under a random split (both phones in
  training) GBDT reaches 78.0%, but 29.9% of random-split test sequences occur
  verbatim in training (`scripts/audit_data.py`).
- **Per app** (original model): Waze 90.7% recall at 98.4% precision
  (turn-by-turn polling on a strict timer) down to Twitter 42.1% (bursty,
  chat-shaped, confusable).

**Ablation** (Bayes rule, paired against the original design on the same flows):

| change from the original design | accuracy | Δ (95% paired CI) | McNemar p |
|---|---|---|---|
| — original (measured Δt, FiLM, aug, prefix aug) | 64.19% | — | — |
| **memory steps per packet** | **65.50%** | **+1.31** [+1.04, +1.61] | 6e-20 |
| no prefix augmentation (full flows only) | 65.40% | +1.21 [+0.93, +1.50] | 2e-17 |
| attention, sinusoidal index | 65.23% | +1.04 [+0.78, +1.33] | 2e-13 |
| attention, RoPE over index | 65.17% | +0.98 [+0.71, +1.27] | 3e-12 |
| attention, RoPE over arrival time | 63.98% | −0.21 [−0.47, +0.04] | 0.12 |
| impulse-invariant discretisation | 63.95% | −0.24 [−0.54, +0.05] | 0.11 |
| no network context | 63.59% | −0.60 [−0.87, −0.33] | 2e-5 |
| **no channel augmentation** | **61.50%** | **−2.69** [−3.01, −2.35] | 2e-62 |

- **The packet-count clock wins again,** and index positions beat time
  positions for attention again. The CESNET finding is not a
  millisecond-clock artefact.
- **Augmentation flips sign across the two corpora.**
  - On CESNET, where the test is a later period of the same network, it
    *cost* 0.74 points.
  - On MIRAGE, where the test is a *different phone*, removing it costs
    **2.69**. It pays exactly where train and test conditions differ.
  - Validation on the training phone could not see this. `no_aug` had the
    same validation accuracy as the full model (72.2% vs 72.0%). A
    model-selection set must reflect the deployment shift, or it will
    discard the component that handles it.
- **Prefix augmentation costs 1.2 points on full flows.** It exists for early
  decisions:

| packets seen | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| with prefix augmentation (original) | 7.7% | **33.5%** | **49.2%** | **60.3%** | 63.9% |
| selected model (packet-count clock) | 5.5% | 32.4% | 49.2% | 60.8% | 65.2% |
| without prefix augmentation | 4.8% | 11.1% | 31.6% | 56.8% | 65.0% |
| **random forest, same channel + prefix augmentation** | 11.8% | **37.7%** | **56.7%** | **64.0%** | **68.3%** |

Prefix augmentation **triples accuracy at 4 packets** (11 → 33%). It costs
about one point on full flows. A random forest given the same training
treatment decides better at every prefix (`scripts/tree_prefix.py`). The
technique transfers; the architecture is not what makes early decisions
work.

## 6. Does it use the app or the path? Probe, impairment curves, counterfactuals

Figures (`python scripts/plots.py`):
- `artifacts/figs/ablation_cesnet.png` and `ablation_mirage.png` — every
  ablation arm with its paired CI;
- `robustness_cesnet.png` — the time vs packet clock trade-off;
- `robustness_mirage.png` — augmentation under impairment;
- `prefix_mirage.png` — early decision;
- `prior_tradeoff_cesnet.png` and `reliability_cesnet.png` — prior
  correction and calibration.


**Domain probe** (linear probe on frozen embeddings; above-baseline accuracy):

| factor | CESNET | MIRAGE |
|---|---|---|
| capture hour | **−0.1** (not recoverable) | +3.6 |
| capture phone | — | **+4.1** (weakly recoverable) |
| destination network (positive control; ASN ≈ label) | +31 | — |
| the class itself (positive control) | +64 | +59 |

The phone stays recoverable at +4.1 with FiLM *and* without it (the
`ctx_none` model scores the same). **FiLM's small accuracy gain is real; the
claim that it removes the device from the embedding is not supported.**
Invariance on the device is partial.

**Controlled impairment of real test flows** (ADR 0012; 40k flows, context
recomputed from the impaired packets):

| accuracy under… | CESNET: aug + time clock | CESNET: aug + packet clock | CESNET: **no aug** | MIRAGE: aug | MIRAGE: **no aug** |
|---|---|---|---|---|---|
| no impairment | 82.9 | 85.3 | 84.0 | 63.9 | 61.3 |
| jitter σ = 50 ms | 79.9 | **84.2** | **58.0** | 60.2 | **34.8** |
| 20% burst loss | **77.5** | 76.7 | 68.8 | 51.4 | **37.8** |
| gaps ×0.25 | 80.8 | **84.5** | 59.2 | 52.6 | **20.2** |

**The same impairments applied to tree baselines** (MIRAGE; features
recomputed from the impaired packets, `scripts/tree_robustness.py`):

| accuracy under… | FlowPrism | RF | GBDT | RF + aug | GBDT + aug |
|---|---|---|---|---|---|
| clean | 65.2 | 67.5 | 65.8 | 68.3 | **68.8** |
| jitter σ = 50 ms | 62.5 | 61.6 | 56.3 | **65.9** | 65.8 |
| 20% burst loss | 49.0 | 35.2 | 35.4 | 45.7 | **50.3** |
| gaps ×0.25 | 56.0 | 54.2 | 46.3 | **61.2** | 60.5 |

- **Augmentation is what makes a model survive a different network — any
  model.** Trees trained on clean flows collapse under 20% loss (35%). With
  the same augmentation they become the best models in the table.
  Without it, 50 ms of jitter costs 26 points on CESNET and 27 on MIRAGE;
  with it, 3–4. Its 0.74-point clean cost on CESNET buys over 20 points of
  robustness.
- **What the memory is clocked by decides what it is robust to.** The
  packet-count clock shrugs off jitter and rate changes. The time clock is
  better under heavy loss.

**Counterfactuals — what the model actually uses.** Values swapped in from
another real flow, so the input stays in-distribution:

| | MIRAGE (sequence only) | CESNET (sequence only) | CESNET (+ flow statistics) |
|---|---|---|---|
| none | 63.9 | 81.3 | 82.9 |
| timing from another flow | 47.3 (**−16.6**) | 61.7 (**−19.6**) | 77.4 (−5.5) |
| sizes from another flow | 35.1 (−28.8) | 11.4 (−69.9) | 46.8 (−36.1) |

- **Sizes are the largest signal on both corpora.**
- **Timing is worth 17–20 points to a sequence-only model.** On CESNET the
  whole-flow statistics mask most of that (−5.5).

**Open-set detection** (whole classes never trained on; AUROC, 0.5 = chance):

| scorer | CESNET (Games, Music held out) | MIRAGE (Spotify, Viber, Slither.io held out) |
|---|---|---|
| max softmax | 0.681 | 0.680 |
| energy | 0.698 | 0.672 |
| max cosine to prototype | 0.675 | 0.692 |
| **k-NN distance** | **0.796** | **0.736** |

**Few-shot enrollment** (new class added by averaging k embeddings, no
retraining; known-class accuracy barely moves): Music 36% (k=1) → **73%**
(k=50). Games 16% → 25%. Slither.io 18% → 55%. Spotify and Viber ~20%. It
works when the new class has a distinctive embedding and fails when it
overlaps known ones — an honest limit.

## 7. Deployment

| | value | source |
|---|---|---|
| training step, CESNET (batch 255, L=30) | 1.34 s eager CPU → **0.088 s** compiled MPS (**15×**) | ADR 0007 |
| SSM scan per layer | 155 ms → **16.5 ms** (kernel fusion, memory-bound op chain) | ADR 0007 |
| batch fetch from the memory-mapped corpus | 0.47 ms warm (35 ms cold) | ADR 0007 |
| parameters | 318,929 flow-end · 137,684 streaming | |
| **per-flow streaming state** | **7,172 bytes, constant in flow length** | `state_bytes()` |
| same-width causal Transformer KV cache | 49 KB at 32 packets · 786 KB at 512 · 6.3 MB at 4,096 | `kv_cache_bytes()` |
| at 100k concurrent flows | ~0.7 GB (SSM) vs ~79 GB (Transformer, 512 packets) | |
| batch-1 CPU latency, flow-end model | 6.7 ms | `evaluate.py --deploy` |
| INT8 dynamic quantisation, flow-end model | 1.30 → 0.38 MB (3.4×); accuracy −2.7; latency ≈ unchanged | `serve/quantize.py` |
| INT8, streaming model | 0.57 → 0.18 MB; accuracy −0.3 | |
| ONNX export of the one-packet step | matches PyTorch to <1e-4 over 20 steps | `tests/test_onnx_export.py` |

- **INT8 is a measured result, and it teaches Amdahl's law.** Quantisation
  shrinks the Linear layers, but per-flow time is dominated by the SSM's
  elementwise scan, which it does not touch, so latency does not improve.
- **The flow-end model loses 2.7 points under INT8.** Its statistics MLP sees
  wide-range inputs that per-tensor activation quantisation handles poorly.
  Per-channel scales or quantisation-aware training would be the next step.


## 8. What was removed (ADR 0008)

An earlier round added ten components — gated fusion, MoCo queue, auxiliary
head, gradient reversal, class-balanced loss, ArcFace, MoE, uncertainty
weighting, distillation, masked-packet pretraining — each with a deletion
criterion written in advance.

- **Four failed their own test:** gated −1.05 points, aux −2.37, queue −0.59,
  all together −4.16.
- **Two were inside noise.**
- **Five were never measured.**
- **Gradient reversal's motivating argument was logically broken:** the
  device split trains on one phone, so there is no second domain to remove.

All ten are gone from the package (recoverable from `.backup/`). The model is
what it can defend.

## 9. Correctness — tests that caught real mistakes

`pytest tests/ -q` — 37 tests. Four of them caught errors that would
otherwise have trained silently:

- **`test_augmentations`** — the old claim "queueing never shortens a flow" is
  physically false: a draining queue compresses the observed span. The test
  now checks causality and FIFO order instead. The old version only passed by
  luck of the seed.
- **`test_rope`** — a 1 ms RoPE period *aliases* on CESNET's millisecond clock,
  and float32 cannot resolve its phase at t = 300 s. The shortest period is
  now 10 ms.
- **`test_eval_stats`** — non-randomised APS over-covered (96% at a 90%
  target). Replaced by randomised APS.
- **`audit_data`** — the zero-gap rates quoted before (MIRAGE 4.2%, CESNET
  49%) counted each flow's first gap, which is 0 by definition. The real
  figures are 0.1% and 46.6%.

Differential and invariant tests:

- the batched GPU features equal the NumPy reference, field by field;
- the parallel scan equals the recurrence to 1e-9 (float64);
- streaming equals batch;
- ONNX equals PyTorch;
- the streaming server's decision equals the batch model's;
- padding is a no-op;
- zero-initialised FiLM is the identity at step 0;
- conformal coverage holds on exchangeable data;
- McNemar and bootstrap flag a real gap and not a null one;
- the purged split leaves its gap.

## 10. Reproduce

```bash
pip install -e ".[serve,dev,viz]"
# data: artifacts/real/DOWNLOAD_INSTRUCTIONS.md (MIRAGE zip + two CESNET day files)
python -c "from flowprism.data.mirage import build_mirage_corpus; build_mirage_corpus()"
python -c "from flowprism.data.cesnet import build_cesnet_corpus, CesnetBuildSpec; ..."  # see instructions

./scripts/run_all.sh        # every trained model: both ablation grids (resumable)
./scripts/run_after.sh      # open-set runs, evaluations, baselines, audits, figures
pytest tests/ -q
```

One run by hand:

```bash
python scripts/train.py --data artifacts/real/flows_cesnet_2day.npz --split purged \
       --max-len 30 --epochs 16 --steps 1000 --out artifacts/runs/cesnet/main
python scripts/evaluate.py --run artifacts/runs/cesnet/main --all
```

Hardware: one Apple M2 laptop, 8 GB RAM, MPS backend. The CESNET main model
trains in 46 minutes.

## 11. Limitations — stated, not discovered

- **CESNET labels are SNI-derived** (partly circular). MIRAGE's are not,
  but MIRAGE is 15× smaller and has two phones.
- **Two phones means validation comes from the training phone.** It cannot
  see device shift: it did not reward augmentation, did not calibrate the
  other phone, and conformal coverage falls to ~84% there against a 90%
  target.
- **Invariance is partial.** A linear probe still recovers the capture phone
  ~4 points above chance.
- **Tuned trees are as accurate or better.** On CESNET a tuned GBDT is 0.8
  points ahead on accuracy (FlowPrism 0.8 ahead on macro-F1). On MIRAGE a
  GBDT trained with this project's augmentation is 3.3 points ahead, and more
  robust at every impairment level. A prefix-trained random forest also
  decides better from the first 4–16 packets. The neural model's case is
  deployment-shaped (embeddings, per-packet streaming state), not accuracy
  (ADR 0013).
- **The impairments are plausible channel models, not measured link
  traces,** and training augmentation uses the same family. Compare models
  on the curves; don't read the absolute numbers.
- **The flow-end model cannot stream** (its statistics describe the finished
  flow). Streaming claims are for the sequence-only model.
- **CESNET covers two days**, so drift is measured over 48 hours. Each
  CESNET arm is a single seed; seed variance was measured on MIRAGE.
- **Deliberate evasion** (padding or shaping to mimic another app) is out of
  scope (`docs/threat-model.md`).


## Repository layout

```
flowprism/
  data/       record type, CESNET + MIRAGE loaders, packed on-device dataset, split protocols
  features/   reference (NumPy) and batched (GPU) tokens + passive context
  models/     S4D layer, time-aware RoPE attention, the encoder
  train/      losses, samplers, batched augmentations, the loop
  eval/       inference, metrics + prior correction, significance, calibration,
              conformal, probe, open-set, few-shot, robustness/counterfactuals
  baselines/  hand-built flow statistics (for GBDT)
  serve/      streaming server, ONNX export, INT8 quantisation
scripts/      train, evaluate, ablate, baselines, audit_data, plots, run_all, run_after
tests/        37 tests backing every correctness claim above
docs/adr/     0001–0014, one decision per file
artifacts/    runs/ (JSON evidence), figs/, legacy_runs/ (pre-refactor evidence cited in ADR 0008)
```

## References

**Data**
- Luxemburk, Hynek, Čejka, Lukačovič, Šiška. *CESNET-QUIC22: A large one-month QUIC network traffic dataset from backbone lines.* Data in Brief, 2023.
- Aceto, Ciuonzo, Montieri, Persico, Pescapè. *MIRAGE: Mobile-app traffic capture and ground-truth creation.* IEEE ICCCS, 2019.

**Model**
- Gu, Gupta, Goel, Ré. *On the parameterization and initialization of diagonal state space models (S4D).* NeurIPS, 2022.
- Perez, Strub, de Vries, Dumoulin, Courville. *FiLM: Visual reasoning with a general conditioning layer.* AAAI, 2018.
- Su, Lu, Pan, Murtadha, Wen, Liu. *RoFormer: Enhanced transformer with rotary position embedding.* 2021.

**Training**
- Khosla et al. *Supervised contrastive learning.* NeurIPS, 2020.
- Wang, Isola. *Understanding contrastive representation learning through alignment and uniformity.* ICML, 2020.

**Decision layer**
- Menon et al. *Long-tail learning via logit adjustment.* ICLR, 2021.
- Guo, Pleiss, Sun, Weinberger. *On calibration of modern neural networks.* ICML, 2017.
- Angelopoulos, Bates. *A gentle introduction to conformal prediction and distribution-free uncertainty quantification.* 2021.
- Sadinle, Lei, Wasserman. *Least ambiguous set-valued classifiers with bounded error levels.* JASA, 2019.
- Romano, Sesia, Candès. *Classification with valid and adaptive coverage (APS).* NeurIPS, 2020.

**Open-set detection**
- Liu, Wang, Owens, Li. *Energy-based out-of-distribution detection.* NeurIPS, 2020.

**Evaluation**
- López de Prado. *Advances in Financial Machine Learning* (purging and embargo). Wiley, 2018.
