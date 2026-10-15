"""The ONNX-exported streaming step must match PyTorch's stream_step over many
sequential packets -- which is what makes the export a faithful deployment of
the trained model, not an approximation of it."""
import pytest
import torch

onnxruntime = pytest.importorskip("onnxruntime")

from flowprism.models.encoder import EncoderConfig, FlowEncoder
from flowprism.serve.onnx_export import export_onnx


def test_onnx_matches_pytorch_streaming(tmp_path):
    torch.manual_seed(0)
    cfg = EncoderConfig(context_mode="film", n_stats=0)
    m = FlowEncoder(cfg).eval()
    sess = onnxruntime.InferenceSession(str(export_onnx(m, tmp_path / "m.onnx", batch=2)),
                                        providers=["CPUExecutionProvider"])
    B = 2
    ctx, mask = torch.randn(B, cfg.n_context), torch.ones(B, cfg.n_context)
    st = m.stream_init(B, ctx, mask)
    state = {
        "state_re": torch.zeros(B, cfg.n_layers, cfg.d_model, cfg.d_state),
        "state_im": torch.zeros(B, cfg.n_layers, cfg.d_model, cfg.d_state),
        "run_sum": torch.zeros(B, cfg.d_model), "run_sumsq": torch.zeros(B, cfg.d_model),
        "run_max": torch.full((B, cfg.d_model), float("-inf")), "run_n": torch.zeros(B, 1),
    }
    max_err = 0.0
    for t in range(20):
        tok, dt = torch.randn(B, cfg.n_token_features), torch.rand(B) * 0.01 + 1e-4
        z_pt, st = m.stream_step(tok, dt, st)
        out = sess.run(None, {"token": tok.numpy(), "dt": dt.numpy(), "ctx": ctx.numpy(),
                              "mask": mask.numpy(), **{k: v.numpy() for k, v in state.items()}})
        z_onnx = torch.from_numpy(out[0])
        state = dict(zip(state, (torch.from_numpy(o) for o in out[2:])))
        max_err = max(max_err, (z_pt - z_onnx).abs().max().item())
    assert max_err < 1e-4
