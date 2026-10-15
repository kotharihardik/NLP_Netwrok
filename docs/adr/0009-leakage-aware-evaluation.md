# 0009 — Leakage-aware evaluation: purged splits, duplicate audit, paired significance

**Status:** accepted

## Context
Three ways the earlier numbers could have been wrong without anything looking
broken:

1. **Leakage across the split.** In real traffic, flows from one user session
   seconds apart are near-identical. A random split puts them on both sides,
   and the model scores by recognising the session.
2. **Exact duplicates.** Short flows are highly repetitive: many share an
   identical sequence of (direction, size) packets. Some of those duplicates
   carry *different* labels.
3. **Noise read as signal.** The earlier ablation called +0.39 points "inside
   noise" without ever measuring the noise.

## Decision
**Purged temporal split (CESNET)** — `data/splits.py`, borrowed from
time-series ML (López de Prado's purging and embargo):

- flows are ordered by start time and cut at 70% / 85%;
- a flow belongs to a split only if its *whole lifetime*
  `[start, start + duration]` lies inside that split's window;
- a 15-minute embargo of discarded traffic separates the windows.

Why 15 minutes: longer than the exporter's 6-minute active timeout (so no
flow can straddle a cut), and it costs only 1.4% of flows (measured: 0 min →
0.01% dropped, 5 → 0.47%, 15 → 1.40%, 60 → 5.50%).

**Device split (MIRAGE)** — train on one phone, test on the other. Different
radio, TCP stack and capture clock.

**Duplicate audit** — `scripts/audit_data.py`. For each protocol it reports
the share of test flows whose exact packet sequence also occurs in training,
the share where it occurs *with a different label* (an error floor for any
sequence-only model), and the model's accuracy on duplicated vs never-seen
sequences.

**Paired significance for every comparison** — `eval/significance.py`:

- a *paired* bootstrap interval on the accuracy difference, with both models
  scored on the same resampled flows each time. Pairing cancels the shared
  difficulty of the test set, so it is much tighter than two separate
  intervals;
- an exact **McNemar** test on the discordant flows (one model right, the
  other wrong). Flows both models get right or wrong carry no information
  about which model is better.

## Consequences
- An ablation arm is said to "matter" only if its paired 95% interval
  excludes zero.
- The bootstrap covers test-sampling noise, **not seed-to-seed training
  variance**. Seed variance is measured separately by re-training the MIRAGE
  model with two more seeds. The two are different questions and are
  reported separately.

## Result
MIRAGE (from `artifacts/runs/mirage/audit.json`):

| split | test seqs also in train | …with a different label |
|---|---|---|
| random | 29.9% | 10.2% |
| device | 11.3% | 4.6% |

On the device split the 40-epoch model scores 66.8% on duplicated sequences vs
63.5% on never-seen ones. The random split's advantage is largely a larger share of
lookup-able flows.

CESNET (`artifacts/runs/cesnet/audit.json`, `gbdt.json`):

| split | test seqs also in train | …with a different label | GBDT (stats) accuracy |
|---|---|---|---|
| random | 13.0% | 5.4% | 74.4% |
| temporal | 8.7% | 3.6% | 70.7% |
| purged, 15-min embargo | 8.7% | 3.6% | 69.7% |
| purged, 60-min embargo | — | — | 69.8% |

- **The random split overstates by ~5 points.**
- **Purging costs another point.** Widening the embargo beyond 15 minutes
  changes nothing.
- **On CESNET the model is *worse* on duplicated sequences** (70.7% vs
  84.2% on never-seen ones). Duplicates are short, ambiguous flows, not easy
  lookups.

**Seed variance** (MIRAGE, 3 training seeds, identical split): 64.14 ± 0.39.
The first attempt shared one seed between the split and training, so a
"seed repeat" held out the other phone. The split seed is now separate
(`--split-seed`).
