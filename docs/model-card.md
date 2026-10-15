# Model card — FlowPrism flow encoder

## Intended use
Classify an encrypted network flow's traffic type from packet timing, size and
direction alone — no payload, no addresses, no SNI — and turn the result into
a *safe* QoS decision: a calibrated prediction set, and priority only when
every plausible label is latency-sensitive. Also produces a 128-d embedding
used for open-set detection and few-shot enrollment of new classes.

## Two deployment modes, kept separate
| mode | inputs | corpus | use |
|---|---|---|---|
| **flow-end** | first 30 packets + whole-flow size/gap histograms and totals | CESNET-QUIC22 | offline / end-of-flow labelling, capacity planning |
| **streaming** | first ≤32 packets only, decided as they arrive | MIRAGE-2019 | early decision, per-packet O(1) state |

The flow-end model cannot stream: its statistics describe the finished flow.

## Architecture
- **Mixer:** 3 × S4D blocks (d_model 64, d_state 4, complex poles), stepping
  once per packet with a learned per-channel step (chosen on validation over
  stepping by the measured gap, which lost on both corpora — ADR 0002), GLU
  channel mixing, pre-norm residuals. The gap enters as a token feature.
- **Context:** FiLM (γ, β per block, zero-initialised) from 17 passive path
  estimates (with validity bits) computed from the first 8 packets.
- **Pooling:** mean/std/max/last (all streamable), plus a statistics MLP in
  flow-end mode.
- **Output:** 128-d unit-norm embedding, a linear head, and a SupCon projection
  (training only).
- **Size:** 318,929 parameters flow-end, 137,684 streaming. Streaming state
  is 7,172 bytes per flow and does not grow with flow length (a
  same-width causal Transformer needs 49 KB of KV cache at 32 packets and
  786 KB at 512).

## Training
- **Loss:** SupCon (τ=0.1) + cross-entropy.
- **Batches:** class × capture-hour balanced (255 = 17 × 15 on CESNET).
- **Augmentation:** physically grounded, on the GPU — queueing, AR(1) jitter,
  Gilbert-Elliott loss, rate change, crop — plus prefix truncation
  (streaming).
- **Optimiser:** AdamW, OneCycle; SSM pole parameters get no weight decay
  and a lower learning rate.
- **Weights:** an EMA of the weights is evaluated and shipped.
- **Budget:** 16k steps on CESNET (3.6 passes, 46 min on an M2 via
  `torch.compile` on MPS).

## Evaluation
See the README results section and `docs/adr/0009`–`0012`:

- **Splits:** purged temporal (CESNET), held-out device (MIRAGE).
- **Metrics:** paired bootstrap CIs and McNemar tests; prior-correction
  trade-off; temperature scaling; conformal sets; domain probe with controls;
  counterfactual reliance; controlled impairment curves; early-exit curve;
  open-set and few-shot; INT8.

## Known limitations
- **Tuned tree ensembles match it on accuracy.** CESNET: GBDT +0.8 accuracy,
  FlowPrism +0.8 macro-F1. MIRAGE: GBDT trained with the same augmentation
  is +3.3 and more robust. Choose this model for its embedding and
  per-packet streaming state, not for accuracy (ADR 0013).
- **CESNET labels derive from the SNI** (partly circular). MIRAGE labels do
  not, but MIRAGE is small and has two devices.
- **Calibration does not transfer across devices.** A temperature fit on the
  training phone does not fix confidence on the other phone, and conformal
  coverage falls below target on the held-out device. Both are measured and
  reported as shift, not hidden.
- **The capture device stays weakly recoverable** from the embedding (a few
  points above chance). Invariance is partial.
- **The perturbation operators are plausible, not measured** channel models.
- **Deliberate evasion (traffic shaping to mimic another app) is out of
  scope.** See `docs/threat-model.md`.

## Dual use
The same capability serves QoS and traffic discrimination or censorship.
Types, not users, are classified; nothing is retained beyond packet
metadata; uncertain flows default to "no change".
