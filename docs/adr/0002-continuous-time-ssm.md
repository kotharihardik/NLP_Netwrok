# 0002 — Diagonal SSM: the measured gap is an input, the packet index is the clock

**Status:** revised by its own ablation — the recurrence now steps per packet; the gap is kept as an input

## Context
Packets are events in continuous time, not a uniformly spaced sequence. The
obvious encoders — LSTM, Transformer, 1D-CNN — treat the sequence as evenly
spaced and pass the inter-arrival gap in as one more input feature. That is a
weaker way to say "time elapsed" than making the gap *govern* how much the
model forgets.

## Decision
A diagonal state-space layer (S4D family), written from scratch
(`flowprism/models/ssm.py`):

- **The step size is the measured gap.** Zero-order-hold discretisation uses
  the measured inter-packet gap Δt as the step size, so the state decays by
  exactly as much real time as passed: `Ā = exp(A·Δt)`, `B̄ = (Ā − 1)/A`.
  A per-channel learned scale lets one channel care about milliseconds and
  another about seconds.
- **The poles are complex, not real.** A real pole is a leaky integrator. A
  complex pole is a damped oscillator, so the model can learn a resonator for
  a periodic signal (a 30 Hz game tick, a 4 s video-segment cadence). Poles
  are initialised log-uniformly over 8 ms–12 s time constants and
  0.016–80 Hz, laid out across the whole `d_model × d_state` grid.
- **Complex arithmetic is done on real/imaginary pairs, not `torch.complex`**,
  because ONNX has no complex dtype (ADR 0006).
- **Training uses a chunked associative scan; inference uses the plain
  recurrence.** Both compute the same thing: `tests/test_ssm.py` requires
  agreement to 1e-9 in float64 at any chunk size.
- **Not `mamba-ssm`.** Its fused kernels compute Δt *from the input*, not from
  an externally measured value, and the measured value is the whole point.

## Consequences
- Per-flow inference state is **constant in flow length** (`state_bytes()`).
  A causal Transformer's KV cache grows linearly (`kv_cache_bytes(L)`). This
  is the deployment argument: thousands of concurrent flows.
- The parallel scan is elementwise complex arithmetic over a
  `(batch, length, channels, state)` tensor, which makes it memory-bound.
  Eager PyTorch made it ~10× slower per step than attention. Kernel fusion
  with `torch.compile` closed most of that (ADR 0007).
- Whether the measured gap earns its keep is **tested, not assumed**:
  `--measured-dt 0` replaces Δt with a learned constant step (the ablation in
  `scripts/ablate.py`). The fair comparison against attention gives attention
  real time too (ADR 0010).

## Result — the ablation overturned the premise on CESNET

| CESNET arm (purged test, 238k flows) | accuracy | Δ vs ZOH + measured Δt | McNemar p |
|---|---|---|---|
| ZOH, measured Δt (the original design) | 83.00% | — | — |
| **uniform step** (`--measured-dt 0`: Δt replaced by a learned constant) | **85.26%** | **+2.26 [+2.15, +2.38]** | ≈1e-323 |
| impulse-invariant, measured Δt | 82.78% | −0.22 [−0.34, −0.11] | 1.4e-4 |

On CESNET, *ignoring* the measured gap was 2.3 points better. The token
features still carry the gap as log(1 + Δt ms) in both arms, so the timing
information was not removed. What changed is how the gap enters the
**recurrence**.

**Diagnosis.** Under zero-order hold, `B̄ = (e^{AΔt} − 1)/A ≈ Δt` for small
Δt: each input is weighted by how long it is assumed to be *held*. That is
right for a sampled continuous signal. It is wrong for packets, which are
instantaneous events. CESNET's exporter timestamps in whole milliseconds, so
**46.6% of its inter-packet gaps are exactly 0**, clamped to Δt_min = 2e-5 s. Those packets
enter the state with weight ~2e-5 against ~1e-2 for a packet 10 ms after its
predecessor — **a 500× down-weighting of half the data**, by a modelling
assumption rather than by anything learned. With a uniform step every packet
gets the same weight, which is why that arm wins.

**The principled fix: impulse invariance.** Model each packet as a Dirac
impulse at its arrival time. The exact update is: decay the state for the
elapsed Δt (`Ā = e^{AΔt}`), then add the packet at full weight (`B̄ = 1`).
Measured time still governs *forgetting*, but no longer *how much a packet
counts*. Implemented as `--discretization impulse` (`models/ssm.py`); the scan
and the recurrence agree to 1e-9 and zero-gap packets enter at full weight
(`tests/test_ssm.py`).

**The hypothesis was refuted.** Impulse invariance scored 82.78%, *below* ZOH.
Its validation curve trailed ZOH's from epoch 3 onwards and finished 0.6
points lower. So the down-weighting of zero-gap packets was **not** what
cost accuracy. What helps on CESNET is taking wall-clock time out of the
recurrence's *forgetting* altogether. A step learned per channel, indexed by
packet count, beats decay by measured time — and the gap remains available as
a token feature either way.

The most plausible reading ties back to the project's own thesis. Measured
inter-arrival time is exactly the quantity the network path corrupts (queueing,
jitter), and CESNET adds 1 ms quantisation on top. A memory whose decay follows
that noisy clock inherits the noise; a memory indexed by packet order does
not, and can still *read* the gap as an input. That is a narrower, better
claim than the original "discretise by the measured gap": **the gap is
information to read, not necessarily the clock to forget by** — at least on a
millisecond clock.

**Supporting evidence — the robustness trade-off.** If the uniform model
wins by not letting the noisy clock drive its memory, it should be more robust
to *timing* impairments and less robust to *losing packets*, which shifts a
packet-count index. The impairment curves (ADR 0012, 40k test flows) show
exactly that:

| accuracy drop under… | ZOH, memory clocked by time | uniform, memory clocked by packet count |
|---|---|---|
| jitter σ = 50 ms | −3.0 | **−1.1** |
| gaps ×0.25 (faster bottleneck) | −2.1 | **−0.8** |
| timing taken from another flow | −5.5 | **−2.7** |
| 20% burst loss | **−5.4** | −8.6 |

Each memory is robust to what it does not index by. That trade-off is the
real design lesson, and a more useful thing to say in a design review than
"my SSM uses real time". The decision for CESNET is the uniform step, chosen
on *validation* accuracy (83.9% vs 82.2%), not on the test numbers above.

**The control came back the other way.** MIRAGE has a microsecond clock
with 0.1% zero gaps. If decay by measured time helped wherever the clock is
precise, `uniform_dt` should have lost there. It won again:

| MIRAGE arm (held-out phone, 53k flows, Bayes rule) | accuracy | Δ vs ZOH + measured Δt | McNemar p |
|---|---|---|---|
| ZOH, measured Δt | 64.19% | — | — |
| **uniform step** | **65.50%** | **+1.31** [+1.04, +1.61] | 6e-20 |
| impulse-invariant, measured Δt | 63.95% | −0.24 [−0.54, +0.05] | 0.11 (n.s.) |

So the finding is not a millisecond-clock artefact. It holds on **both
corpora, both clocks, and both architectures** (attention: index positions
beat time positions on both — ADR 0010).

## Decision (revised)
**The gap is information to read; the packet index is the clock to remember
by.**
- Every model keeps the measured gap as a token feature (`log(1 + Δt ms)`).
- The SSM's recurrence steps once per packet with a learned per-channel step
  (`--measured-dt 0`).
- The measured-Δt discretisation stays in the code as the documented
  alternative. It is the better choice under heavy packet loss (it degrades
  less, see the robustness table above), which is the kind of trade-off a
  deployment could legitimately choose.
- The selected configurations were chosen on validation accuracy on both
  corpora (CESNET 83.9% vs 82.2%; MIRAGE 72.8% vs 72.0%).

## What would change this
If attention given real time (ADR 0010) matches the SSM on accuracy, the
SSM's remaining argument is constant per-flow state for streaming. That is a
deployment argument, not an accuracy one, and should be stated as such.
