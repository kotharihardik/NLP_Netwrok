"""Streaming inference must reproduce the batch (parallel-scan) forward pass
exactly -- this is the property that makes the ONNX-exported recurrence a
faithful export of what was trained, not a different model that happens to
look similar.
"""
import torch
from flowprism.models.encoder import EncoderConfig, FlowEncoder


def test_streaming_matches_batch():
    torch.manual_seed(0)
    cfg = EncoderConfig(context_mode="film")
    m = FlowEncoder(cfg).eval()
    B, L = 2, 60
    tok = torch.randn(B, L, cfg.n_token_features)
    dt = torch.rand(B, L) * 0.02 + 1e-4
    ctx = torch.randn(B, cfg.n_context)
    mask = torch.ones(B, cfg.n_context)
    z_batch = m.encode(tok, dt, torch.tensor([L, L]), ctx, mask)
    st = m.stream_init(B, ctx, mask)
    z_stream = None
    for t in range(L):
        z_stream, st = m.stream_step(tok[:, t], dt[:, t], st)
    assert torch.allclose(z_batch, z_stream, atol=1e-5)


def test_state_bytes_independent_of_length():
    cfg = EncoderConfig()
    m = FlowEncoder(cfg)
    # state_bytes is computed from cfg, not from any sequence -- assert the
    # claim structurally: it does not take a length argument at all.
    import inspect
    assert "length" not in inspect.signature(m.state_bytes).parameters
    assert m.state_bytes() > 0


def test_context_modes_produce_different_params():
    n = {mode: FlowEncoder(EncoderConfig(context_mode=mode)).n_params()
        for mode in ("film", "concat", "none")}
    assert len(set(n.values())) == 3
