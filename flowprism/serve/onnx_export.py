"""Export the streaming recurrence to ONNX -- one packet in, one embedding out.

The exported graph is `stream_step`, not the training-time parallel scan.  The
scan exists to make training fast; a deployed server processes one arriving
packet at a time, so the graph that must be fast at inference is the O(1)
recurrence.  Exporting the whole model and hoping ONNX Runtime turns the scan
into a step generally does not work -- the scan's shape depends on the
*sequence* it was traced with.

State is threaded as explicit tensors (ONNX has no dict-of-tuples), and the
SSM's complex state as separate real/imaginary stacks (ONNX has no complex
dtype -- which is also why `models/ssm.py` never uses torch.complex).
`tests/test_onnx_export.py` checks ONNX Runtime against PyTorch step by step.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from ..models.encoder import FlowEncoder


class StreamStepModule(nn.Module):
    def __init__(self, encoder: FlowEncoder):
        super().__init__()
        self.enc = encoder

    def forward(self, token, dt, ctx, mask, state_re, state_im,
                run_sum, run_sumsq, run_max, run_n):
        """token (B,7), dt (B,), ctx/mask (B,17), state_re/im (B, n_layers, H, N).
        The pooling accumulators mirror FlowEncoder._pool; the test holds them
        to agreement with the PyTorch streaming path."""
        films = self.enc._films(ctx, mask)
        x = self.enc.embed(token)
        new_re, new_im = [], []
        for l, (blk, f) in enumerate(zip(self.enc.blocks, films)):
            x, st = blk.step(x, dt, (state_re[:, l], state_im[:, l]), f)
            new_re.append(st[0]); new_im.append(st[1])
        h = self.enc.norm(x)
        run_sum, run_sumsq = run_sum + h, run_sumsq + h * h
        run_max, run_n = torch.maximum(run_max, h), run_n + 1.0
        mean = run_sum / run_n
        std = (run_sumsq / run_n - mean * mean).clamp(min=1e-6).sqrt()
        z = self.enc._head(torch.cat([mean, std, run_max, h], dim=-1), ctx, mask, None)
        return (z, self.enc.classifier(z), torch.stack(new_re, 1), torch.stack(new_im, 1),
                run_sum, run_sumsq, run_max, run_n)


def export_onnx(encoder: FlowEncoder, path: str | Path, batch: int = 1) -> Path:
    if encoder.cfg.n_stats:
        raise ValueError("export the sequence-only (streaming) model")
    encoder.eval()
    cfg, B = encoder.cfg, batch
    args = (torch.randn(B, cfg.n_token_features), torch.rand(B) * 0.01 + 1e-4,
            torch.randn(B, cfg.n_context), torch.ones(B, cfg.n_context),
            torch.zeros(B, cfg.n_layers, cfg.d_model, cfg.d_state),
            torch.zeros(B, cfg.n_layers, cfg.d_model, cfg.d_state),
            torch.zeros(B, cfg.d_model), torch.zeros(B, cfg.d_model),
            torch.full((B, cfg.d_model), -1e30), torch.zeros(B, 1))
    names = ["token", "dt", "ctx", "mask", "state_re", "state_im",
             "run_sum", "run_sumsq", "run_max", "run_n"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        StreamStepModule(encoder).eval(), args, str(path), input_names=names,
        output_names=["z", "logits", "state_re_out", "state_im_out", "run_sum_out",
                      "run_sumsq_out", "run_max_out", "run_n_out"],
        dynamic_axes={n: {0: "batch"} for n in names}, opset_version=18, dynamo=False)
    return path
