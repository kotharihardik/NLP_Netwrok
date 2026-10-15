# 0011 — Calibrated confidence, conformal prediction sets, and the QoS promotion rule

**Status:** accepted

## Context
This classifier's output is *acted on*:

- the streaming server early-exits when confidence clears a threshold;
- a QoS scheduler would move a flow into a low-latency queue.

Two failure modes matter more than raw accuracy:

- **over-confidence**: early exit on flows the model gets wrong;
- **promoting a flow that is not latency-sensitive**: every wrong promotion
  steals capacity from real-time traffic.

## Decision
1. **Temperature scaling** (Guo et al. 2017). One scalar T is fit on
   validation by minimising NLL, and all logits are divided by it. It cannot
   change the argmax, so accuracy is untouched; only confidence is rescaled.
   ECE is reported before and after.
2. **Split conformal prediction** (`eval/conformal.py`). The model outputs a
   *set* of labels with the finite-sample guarantee
   `P(true label ∈ set) ≥ 1 − α`, assuming only exchangeability. Three
   nonconformity scores:
   - **LAC** (1 − p_y): smallest sets;
   - **APS** (randomised; Romano et al. 2020): set size adapts to difficulty.
     The non-randomised version over-covered in a test (96% at a 90% target)
     because a discrete score cannot hit the quantile exactly;
   - **class-conditional (Mondrian) LAC**: one threshold per class, so the
     guarantee holds for *each* class, including 0.2% Videoconferencing,
     which a marginal guarantee can leave badly under-covered.
3. **The QoS rule.** Promote a flow to the priority band only if its
   prediction set is non-empty and *every* label in it is latency-sensitive
   (Videoconferencing, Games, Instant messaging). It is compared against
   "promote if the argmax is latency-sensitive" and "…and p ≥ 0.9".

## Why conformal and not just a probability threshold
A threshold on the top probability says nothing about the *runner-up*. A flow
at 0.91 "Games" / 0.08 "Streaming" passes a 0.9 threshold. Its prediction set
at α=0.1 may be {Games, Streaming}, which the rule correctly refuses to
promote. The set encodes "every plausible explanation needs low latency", and
its size is calibrated by data, not by a hand-picked number.

## The honest caveat, turned into a measurement
The guarantee needs calibration and test data to be exchangeable. A temporal
split breaks that on purpose: test traffic is later than calibration traffic.
**Realised test coverage minus the 90% target is therefore a direct readout
of drift across the capture window.**

## Result (CESNET main model, purged test split, 238k flows)

**Calibration.** T = 1.13 (fit on validation). ECE 0.031 → **0.015** on test.

**Conformal sets** (calibrated on validation, scored on later traffic):

| α | method | coverage | mean set size | worst class |
|---|---|---|---|---|
| 0.10 | LAC | **0.905** | **1.30** | 0.817 (Information systems) |
| 0.10 | APS (randomised) | 0.904 | 1.70 | 0.832 |
| 0.10 | class-conditional | 0.899 | 1.23 | 0.757 |
| 0.05 | LAC | 0.955 | 1.82 | — |

Marginal coverage held on traffic from a *later* time window: 48 hours of
drift did not break it. The per-class picture is less clean. The
class-conditional variant has the *worst* worst-class coverage (Information
systems, 0.757). Each class's threshold is fit on that class's validation
flows alone, so it inherits that class's drift in full, whereas LAC's single
threshold averages drift across classes. A per-class guarantee is only as good
as per-class exchangeability.

**The QoS rule** (latency-sensitive = Videoconferencing, Games, Instant messaging):

| rule | precision | recall | wrong promotions per 1,000 flows |
|---|---|---|---|
| argmax is latency-sensitive | 0.862 | **0.880** | 14.6 |
| **conformal set ⊆ latency-sensitive (α = 0.1)** | 0.944 | 0.769 | **4.7** |
| argmax latency-sensitive and p ≥ 0.9 | **0.981** | 0.656 | 1.3 |

The conformal rule cuts wrong promotions ~3× against the argmax rule and keeps
77% recall. A hand-picked 0.9 threshold is more conservative still. Conformal
is not "better" than every threshold. What it offers is an operating point
that comes from a stated coverage level calibrated on data, not a
hand-picked number, and it can be moved with a single α.

**On the held-out MIRAGE phone** exchangeability is broken by design:
- 20-epoch model: LAC coverage 0.837 against the 0.90 target;
- temperature fit on the training phone did not improve ECE on the other
  phone (0.035 → 0.036).

Calibration and coverage are properties of a *domain*, and the gap is the
measurement of the device shift. The 40-epoch MIRAGE model is the same:
LAC coverage 0.837 against 0.90, ECE 0.041 → 0.039.
