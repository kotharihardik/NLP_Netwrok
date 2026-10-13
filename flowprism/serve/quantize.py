"""Post-training dynamic INT8 quantisation, measured rather than assumed.

Dynamic quantisation stores every nn.Linear weight as int8 (4x smaller than
fp32) and quantises activations on the fly, with no calibration data and no
retraining.  It is the cheapest deployment optimisation there is, so it is
worth knowing exactly what it buys *for this model*:

  * size   -- the Linear layers are most of the parameters, so the file
              shrinks ~3.5x;
  * speed  -- measured, NOT assumed.  The per-flow cost of this model is
              dominated by the SSM scan (elementwise complex arithmetic that
              quantisation does not touch), so by Amdahl's law shrinking the
              Linear layers barely moves latency -- and the quantise/
              dequantise overhead can make batch-1 inference slower;
  * accuracy -- the argmax agreement with the fp32 model on real test flows.

Note: eager-mode `torch.ao.quantization` is deprecated in favour of `torchao`;
it is used here because it needs no extra dependency and the measurement,
not the API, is the point.
"""
from __future__ import annotations

import copy
import io
import time
import warnings

import torch
import torch.nn as nn


def quantize_int8(model: nn.Module) -> nn.Module:
    torch.backends.quantized.engine = "qnnpack"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return torch.ao.quantization.quantize_dynamic(
            copy.deepcopy(model).cpu().eval(), {nn.Linear}, dtype=torch.qint8)


def state_dict_bytes(model: nn.Module) -> int:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell()


@torch.no_grad()
def latency_ms(model: nn.Module, inputs: tuple, n: int = 200, warmup: int = 10) -> float:
    for _ in range(warmup):
        model(*inputs)
    t0 = time.perf_counter()
    for _ in range(n):
        model(*inputs)
    return (time.perf_counter() - t0) / n * 1000
