# Threat model — what the system assumes about the network and the traffic

## In scope
- **Passive observation only.** The model sees packet timing, size and
  direction for the first ≤30–32 packets of a flow, plus (CESNET, flow-end
  mode) whole-flow size/timing histograms. It never sees payload, keys,
  addresses, ports or the SNI; the record type cannot carry them.
- **Network conditions that vary independently of the application:**
  queueing delay, jitter, loss, bottleneck rate. This is the premise of the
  invariance claim, tested by the domain probe and by perturbation curves on
  real flows (ADR 0012).
- **Incidental impairment,** not adversarial. The perturbation operators model
  what a network does to traffic by accident.

## Out of scope — stated, not discovered
- **Deliberate evasion.** A sender who shapes or pads traffic to mimic another
  application's cadence is not modelled or defended against.
- **Label noise as an attack.** CESNET labels come from the SNI. Domain
  fronting or ECH (Encrypted Client Hello) would change what the ground truth
  even means.
- **Multi-flow correlation** (e.g. website fingerprinting across the
  connections of one page load). Classification is strictly per flow.
- **Confidentiality of the decision.** The QoS rule assumes a trusted
  scheduler. If endpoints could observe their own classification they could
  adapt to it.

## Safety property of the control rule
A flow is promoted to the priority band only when its conformal prediction set
is non-empty and contains only latency-sensitive classes (ADR 0011).
Uncertain and undecided flows get default treatment. **The worst case for a
low-confidence flow is "no benefit", never "harm".**

## Dual use
Traffic classification serves QoS and capacity planning; the same capability
serves traffic discrimination and censorship. This project classifies traffic
*types*, retains no payload, and defaults to "no change" when uncertain. The
capability is dual-use regardless of those mitigations; that is a policy
boundary, not a modelling one.
