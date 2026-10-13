"""Streaming inference: raw packets in, an early, confidence-gated decision out.

Per-flow state is the SSM recurrence (`FlowEncoder.state_bytes()`, constant in
flow length) plus a buffer of at most `ctx_window` raw packets.  Why the
buffer: the path context is estimated from the flow's first `ctx_window`
packets and then frozen -- the same rule training used (`features.batched`),
so the streaming model sees exactly the inputs it was trained on:

  packet k <= ctx_window   context = estimate from the k packets so far; the
                           <= 8 buffered packets are replayed through the
                           recurrence under that context (cheap: <= 8 steps)
  packet k >  ctx_window   context frozen; one O(1) recurrence step per packet

A flow is *decided* once it has at least `min_packets` packets AND the
temperature-scaled top-class probability clears `threshold`.  After that it
is never scored again (early exit).  Below the threshold the server still
reports its current best guess, flagged undecided -- the QoS layer treats an
undecided flow exactly as it would with no classifier deployed.
`tests/test_server.py` checks that the decision at the last packet equals the
batch model's prediction on the same flow.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from ..features.batched import batch_context, transform_context
from ..features.extract import MTU


@dataclass
class FlowState:
    buf: list = field(default_factory=list)   # raw (dt, direction, size), <= ctx_window
    t: float = 0.0                            # elapsed time, for the log1p(t) token
    n: int = 0
    stream: dict | None = None
    decided: bool = False
    pred: int | None = None
    prob: float = 0.0
    decided_at: int | None = None


class StreamingClassifier:
    def __init__(self, model, featurizer, classes, temperature: float = 1.0,
                 min_packets: int = 4, threshold: float = 0.9, device="cpu"):
        if model.cfg.n_stats:
            raise ValueError("streaming needs the sequence-only model (stats describe the finished flow)")
        self.model = model.to(device).eval()
        self.f = featurizer
        self.window = featurizer.window
        self.classes, self.T = classes, temperature
        self.min_packets, self.threshold, self.device = min_packets, threshold, device
        self.flows: dict[str, FlowState] = {}

    def _token(self, dt, direction, size, t):
        sn = min(max(size / MTU, 0.0), 1.5)
        tok = torch.tensor([[sn, direction, sn * direction, np.log1p(dt * 1e3), np.log1p(t),
                             float(size < 100), float(size > 1400)]],
                           dtype=torch.float32, device=self.device)
        return (tok - self.f.tm) / self.f.ts

    def _context(self, buf):
        # pad to the fixed window width -- the same padded layout training used
        w = max(self.window, 3)
        arr = torch.zeros(3, 1, w, device=self.device)
        arr[:, 0, :len(buf)] = torch.tensor(buf, dtype=torch.float32, device=self.device).T
        ctx, msk = batch_context(arr[0], arr[1], arr[2],
                                 torch.tensor([len(buf)], device=self.device), self.window)
        return (transform_context(ctx) - self.f.cm) / self.f.cs * msk, msk

    def open_flow(self, fid: str):
        self.flows[fid] = FlowState()

    @torch.no_grad()
    def push_packet(self, fid: str, dt: float, direction: int, size: int) -> FlowState:
        fs = self.flows[fid]
        if fs.decided:
            return fs                          # early exit: no more model calls
        fs.n += 1
        fs.t += dt
        if fs.n <= self.window:
            fs.buf.append((dt, float(direction), float(size)))
            ctx, msk = self._context(fs.buf)
            fs.stream = self.model.stream_init(1, ctx, msk, device=self.device)
            t = 0.0
            for (pdt, pd, ps) in fs.buf:        # replay under the updated context
                t += pdt
                z, fs.stream = self.model.stream_step(
                    self._token(pdt, pd, ps, t), torch.tensor([pdt], device=self.device), fs.stream)
        else:
            z, fs.stream = self.model.stream_step(
                self._token(dt, direction, size, fs.t), torch.tensor([dt], device=self.device),
                fs.stream)
        p = torch.softmax(self.model.classifier(z) / self.T, dim=-1)[0]
        fs.prob, fs.pred = float(p.max()), int(p.argmax())
        if fs.n >= self.min_packets and fs.prob >= self.threshold:
            fs.decided, fs.decided_at = True, fs.n
        return fs

    def close_flow(self, fid: str) -> FlowState:
        return self.flows.pop(fid)
