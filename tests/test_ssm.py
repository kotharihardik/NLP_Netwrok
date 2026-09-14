"""Correctness of the hand-written S4D layer: the parallel scan used for
training must equal the sequential recurrence used for streaming inference
(to numerical precision), independent of chunk size, and gradient
checkpointing must not change gradients.
"""
import torch
from flowprism.models.ssm import S4D


def test_scan_matches_recurrence_double_precision():
    torch.manual_seed(0)
    m = S4D(8, 4).double()
    for p in m.parameters():
        p.data = p.data.double()
    B, L = 3, 137
    u = torch.randn(B, L, 8, dtype=torch.double)
    dt = torch.rand(B, L, dtype=torch.double) * 0.05 + 1e-4
    y_par = m(u, dt, chunk=16, checkpoint=False)
    state = m.init_state(B, dtype=torch.double)
    ys = []
    for t in range(L):
        o, state = m.step(u[:, t], dt[:, t], state)
        ys.append(o)
    y_seq = torch.stack(ys, 1)
    assert (y_par - y_seq).abs().max().item() < 1e-9


def test_chunk_size_invariant():
    torch.manual_seed(1)
    m = S4D(8, 4).double()
    for p in m.parameters():
        p.data = p.data.double()
    u = torch.randn(2, 96, 8, dtype=torch.double)
    dt = torch.rand(2, 96, dtype=torch.double) * 0.02 + 1e-4
    y16 = m(u, dt, chunk=16, checkpoint=False)
    y64 = m(u, dt, chunk=64, checkpoint=False)
    assert torch.allclose(y16, y64, atol=1e-9)


def test_checkpointing_preserves_gradients():
    torch.manual_seed(2)
    m = S4D(8, 4)
    u = torch.randn(2, 96, 8, requires_grad=True)
    dt = torch.rand(2, 96) * 0.02 + 1e-4
    grads = []
    for ck in (False, True):
        m.zero_grad()
        if u.grad is not None:
            u.grad = None
        m(u, dt, chunk=32, checkpoint=ck).sum().backward()
        grads.append(u.grad.clone())
    assert torch.equal(grads[0], grads[1])


def test_poles_are_stable():
    m = S4D(16, 8)
    tau, freq = m.poles()
    assert (tau > 0).all()
    assert (freq >= 0).all()
