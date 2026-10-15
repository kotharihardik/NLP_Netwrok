# 0007 — Profile first: kernel fusion for the scan, and an on-device data pipeline

**Status:** accepted

## Context
The previous ablation study (ADR 0008) was **underpowered**. Each arm saw 0.6
passes over the training data, because one training step took 1.34 s (eager
PyTorch, CPU, batch 256) and a 10-epoch arm already took 35 minutes. Three of
the five components tested there could not have shown an effect at that
budget. The fix was to make training faster, not to shrink the study.

## Measurement before any change (M2, 8 GB)
| configuration | s / step (batch 256, L=30) |
|---|---|
| SSM, eager, CPU | 1.343 |
| SSM, eager, MPS | 0.393 |
| attention, eager, CPU | 0.131 |
| attention, eager, MPS | 0.032 |

Per SSM layer (forward+backward): 182 ms on CPU, 155 ms on MPS.

- **The SSM was ~10× slower than attention per step despite fewer
  parameters.** The scan is a chain of elementwise complex ops (exp, cos,
  sin, multiply, add) over a `(B, L, H, N)` tensor. Every op reads and writes
  the whole tensor, so the scan is **memory-bandwidth bound, not FLOP
  bound**. Attention is dominated by matmuls, which are FLOP bound and
  well-optimised.
- **A sequential Python-loop recurrence was no faster** (195 ms CPU, 140 ms
  MPS): the cost is memory traffic, not the loop.

## Decision
1. **`torch.compile` (TorchInductor) on MPS.** Fusing the elementwise chain
   into a few kernels removes the intermediate reads and writes: **155 →
   16.5 ms per layer (9.4×)**, and the whole step **1.343 s → 0.088 s (15×)**.
   Checked equivalent to eager (max logit difference 9.7e-8) before adopting
   it.
2. **Static shapes.** The model is compiled once for a fixed batch size and
   padded length. Samplers always emit full batches, and the last inference
   batch is padded by repetition. A new shape would trigger a recompile
   (~25 s).
3. **On-device data pipeline.** With the model 15× faster, the old
   per-flow Python loader (NumPy slicing, NumPy tokens, Python loops inside
   augmentations) became the bottleneck.
   - The corpus is padded once at load time into dense
     `(n_flows, max_len)` arrays (CESNET: 1.62M × 30, ~620 MB). A batch is
     then one fancy-index gather.
   - Augmentation, tokenisation, context and normalisation all run as
     batched tensor ops on the GPU.
   - Both AR(1) delay processes are one matmul with a lower-triangular decay
     matrix instead of a per-packet loop.
4. **Kept from before:** discretisation and the C-projection happen *inside*
   each scan chunk, so the `(B, L, H, N)` state is never materialised for the
   whole sequence. Gradient checkpointing is used only for L > 64 (it was
   measured as pure cost at L ≤ 32).

## Consequences
- **Measured end to end with augmentation and on-device context:**
  12.9 steps/s on MIRAGE (batch 240), 9.8 steps/s on CESNET (batch 255, with
  the statistics stream). Every ablation arm now gets 3.6 passes (CESNET) or
  57 passes (MIRAGE) instead of 0.6.
- **Two implementations of the feature code now exist** (NumPy reference,
  batched GPU). A differential test holds them together (ADR 0004).
- **Memory, not compute, is the remaining limit on an 8 GB machine** shared
  with an IDE and a browser. Under memory pressure CESNET training dropped to
  ~5 steps/s.

## Incident: the disk filled up, and the fix
Midway through the ablation grid a training run died writing its checkpoint:
`No space left on device`. Nothing had written large files. The cause was
**swap**:
- macOS keeps swap files on the same disk, and under memory pressure they
  grew to ~11 GB — the free space;
- the ~0.9 GB padded corpus was *anonymous* memory, so the kernel could only
  compress it or write it to swap;
- running an evaluation next to training doubled it.

Fixes, each measured:
1. **Memory-map the padded corpus** from an uncompressed `.npy` cache (598 MB
   for CESNET). File-backed pages are simply dropped under pressure and
   re-read from SSD — they never go to swap — and a second process maps the
   same pages instead of copying them. It is read sequentially once at start
   (1.4 s) so random batch access stays warm: **0.47 ms per batch warm vs
   35 ms cold**.
2. **Do not load what is not used.** The 102-class name strings alone were
   ~200 MB.
3. **The runner guards itself.** It waits while free disk is under 3 GB,
   retries an arm once, and reports `INCOMPLETE: …` instead of `ALL DONE`
   when an arm is missing. The original failure cascaded silently: every
   later arm died on `mkdir` and the queue still reported success.

## Incident: a fused kernel too large for Metal
One ablation arm (`--measured-dt 0` on MIRAGE, L=32) failed to compile:
`no 'buffer' resource location available`. With the measured gap switched
off, the whole discretisation depends only on parameters, and TorchInductor
fused it and the scan into a single Metal kernel with more buffer arguments
than Metal allows per kernel (31). The same configuration at L=30 (CESNET) had
fused differently and compiled. The fix is an opt-in cap,
`--max-fusion 16` (`torch._inductor.config.max_fusion_size`), recorded in the
checkpoint so evaluation compiles the same way. It is opt-in rather than
global, so every other arm keeps exactly the kernels it was trained with.

## What would change this
On a CUDA GPU, a custom fused scan kernel (as in Mamba) would beat the
compiler. At d_model=64 and L≤32 it is not worth maintaining.
