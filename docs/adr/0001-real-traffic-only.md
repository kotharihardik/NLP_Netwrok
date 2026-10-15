# 0001 — Real captured traffic only: CESNET-QUIC22 + MIRAGE-2019

**Status:** accepted (supersedes the original simulated-corpus decision)

## Context

The first version of this project generated its own training data: a
packet-level simulator with ten application archetypes pushed through a
channel model. It was built because the machine had 3.5 GB of free disk and
no Docker. It had two fatal weaknesses as evidence:

- **The same code wrote the traffic and the labels.** A GBDT on 21 hand-built
  statistics scored 100% on it, and the encoder 99.1%. Neither number said
  anything about encrypted-traffic classification.
- **It flattered the method.** The domain probe was at chance on every
  simulated factor, which looked like a clean win. On real traffic the same
  architecture only partly held.

A real-data run later scored 37.4% on MIRAGE against that 99.1%. The gap was
the most informative number the project had produced.

## Decision

Train and evaluate on real captures only. Two corpora, each for a job the
other cannot do:

| | CESNET-QUIC22 | MIRAGE-2019 |
|---|---|---|
| what | ISP backbone QUIC, 2 days (31 Oct–1 Nov 2022) | Android app traffic, 280 volunteers |
| flows used | 1,623,777 (sampled from 7.13M, ≤30k per service) | 112,471 (top 20 apps) |
| label | 17 service categories (from SNI) | 20 apps (from the phone's socket table) |
| timing | integer ms, **46.6% of gaps are 0** | float µs, 0.1% of gaps are 0 |
| split | purged temporal (ADR 0009) | train on one phone, test on the other |
| its job | scale, long tail, temporal drift, headline number | label independence, timing experiments, cross-device test |

- **CESNET alone would be circular.** Its labels come from the SNI, the
  plaintext server name in the handshake. Predicting an SNI-derived label and
  calling it a DPI replacement is partly circular, because the ground truth
  *is* the DPI signal.
- **MIRAGE alone would be small.** Its labels are independent of the wire,
  which answers that critique, but 112k flows is not much.
- **Timing experiments run on MIRAGE.** Robustness curves, streaming and
  early exit all need its continuous clock. CESNET's millisecond quantisation
  would blur exactly the signal under test.

The simulator, the pcap flow assembler (which only ever processed simulated
pcaps) and the simulated QoS link are retired. Their one irreplaceable job
was a *controlled* condition grid. That is now done by perturbing real test
flows with impairments of known severity (ADR 0012).

## Consequences

- Every number in the README comes from traffic the project did not generate.
- Both corpora go through one `FlowRecord` type and one feature
  implementation, so a difference between them is a difference in the data.
- The CESNET builder samples each service by a *probability* derived from the
  published per-day counts, not "first N rows". The CSV is time-ordered, so a
  first-N cap fills popular services early. A temporal split then trains and
  tests on different class mixes (measured on the first build: Search 2.9% →
  0.0%, Games 1.5% → 8.2%). That is a shift created by the sampler, not by
  the traffic.
- The honest limit on MIRAGE: the Kaggle copy has two phones. Validation must
  come from the training phone, so it does not measure cross-device
  generalisation; only test does.

## What would change this

A capture with labelled network conditions (RTT, loss) would restore a truly
controlled experiment on real traffic. None exists publicly, which is the
original reason the simulator was built.
