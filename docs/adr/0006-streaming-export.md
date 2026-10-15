# 0006 — Deploy the recurrence, not the scan; the server replays at most 8 packets

**Status:** accepted

## Context
Training uses a chunked parallel scan because it is what makes gradient
computation fast. A deployed classifier receives one packet at a time.
Exporting the whole model and hoping ONNX Runtime turns the scan into a step
does not work: the scan's shape is tied to the sequence it was traced with.

## Decision
- **Export the step.** `serve/onnx_export.py:StreamStepModule` wraps exactly
  `S4D.step` for every layer, plus the running pooling accumulators (sum,
  sum-of-squares, max, count). State is threaded as explicit tensors: stacked
  real and imaginary parts, since ONNX has no complex type.
- **Pooling is chosen to be streamable.** Mean, std, max and last all have
  O(1) running accumulators, which is why they are used instead of attention
  pooling. Attention pooling would need every past hidden state.
- **The server follows the same context rule as training (ADR 0004).**
  `serve/server.py` buffers the first ≤8 raw packets:
  - until packet 8, each new packet re-estimates the context and replays the
    buffer through the recurrence (at most 8 steps);
  - after packet 8 the context is frozen and each packet is one O(1) step.

  So per-flow memory is the recurrent state plus 8 packets. It is still
  constant, and the server sees exactly the inputs training produced.
- **Early exit.** A flow is decided once it has ≥4 packets and a
  temperature-calibrated top-class probability ≥ θ. After that it is never
  scored again. Undecided flows are reported as such, and the QoS layer
  treats them as unclassified.

## Consequences
- **Verified numerically, not structurally:**
  - `tests/test_encoder.py`: streaming equals the batch forward pass;
  - `tests/test_onnx_export.py`: ONNX Runtime equals PyTorch over 20 steps
    (<1e-4);
  - `tests/test_server.py`: the server's last-packet decision equals the
    batch model's prediction on the same packets.
- **The streaming model is the sequence-only one.** The CESNET statistics
  stream uses whole-flow histograms that do not exist mid-flow, so a model
  that uses them is a flow-end classifier. The two deployment modes are kept
  separate rather than blurred.
