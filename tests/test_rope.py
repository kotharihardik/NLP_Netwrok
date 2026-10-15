"""Time-aware RoPE: the properties that justify using it.

Rotary embeddings make an attention score depend on the *difference* of the
two positions.  With arrival time as the position, that means a pure
propagation-delay shift -- every timestamp moved by the same constant -- is
invisible to attention by construction.
"""
import torch

from flowprism.models.rope import CausalSelfAttention, apply_rope, rope_frequencies


def test_rope_scores_depend_only_on_position_differences():
    torch.manual_seed(0)
    # exact arithmetic (float64): the property is mathematical; float32 phase
    # resolution is a separate, documented constraint (see models/rope.py)
    q, k = torch.randn(1, 2, 6, 16).double(), torch.randn(1, 2, 6, 16).double()
    omega = rope_frequencies(8, "rope_time").double()
    t = torch.rand(1, 6).double().cumsum(1)
    s1 = apply_rope(q, t[..., None] * omega) @ apply_rope(k, t[..., None] * omega).transpose(-1, -2)
    t2 = t + 3.7                          # a constant delay on every packet
    s2 = apply_rope(q, t2[..., None] * omega) @ apply_rope(k, t2[..., None] * omega).transpose(-1, -2)
    assert torch.allclose(s1, s2, atol=1e-9)


def test_rope_preserves_vector_norms():
    x = torch.randn(2, 4, 10, 16)
    ang = torch.rand(2, 10, 8) * 100
    assert torch.allclose(apply_rope(x, ang).norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_time_rope_is_invariant_to_a_delay_on_the_first_gap():
    """Shifting dt[0] shifts every cumulative timestamp equally."""
    torch.manual_seed(1)
    attn = CausalSelfAttention(32, 4, pos="rope_time").eval()
    x = torch.randn(2, 12, 32)
    dt = torch.rand(2, 12) * 0.01
    dt2 = dt.clone()
    dt2[:, 0] += 0.05
    assert torch.allclose(attn(x, dt), attn(x, dt2), atol=1e-4)


def test_attention_is_causal():
    torch.manual_seed(2)
    for pos in ("sinusoidal", "rope_index", "rope_time"):
        attn = CausalSelfAttention(32, 4, pos=pos).eval()
        x, dt = torch.randn(1, 10, 32), torch.rand(1, 10) * 0.01
        y = attn(x, dt)
        x2 = x.clone()
        x2[:, 6:] = torch.randn(1, 4, 32)   # change the future
        assert torch.allclose(y[:, :6], attn(x2, dt)[:, :6], atol=1e-5), pos
