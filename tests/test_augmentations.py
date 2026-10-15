"""Augmentations are only useful if they are physically honest.

A network can delay, drop and re-pace packets; it cannot make time run
backwards, invent packets, or reorder what it delivers.  These tests check
exactly those properties on the batched implementation -- the kind of
inverted-sign or off-by-one bug that would otherwise train silently.
"""
import torch

from flowprism.train import augment as A


def _batch(B=64, L=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    lengths = torch.randint(4, L + 1, (B,), generator=g)
    v = torch.arange(L)[None, :] < lengths[:, None]
    dt = torch.empty(B, L).exponential_(generator=g) * 0.01 * v
    dt[:, 0] = 0.0
    d = torch.where(torch.rand(B, L, generator=g) < 0.5, 1.0, -1.0) * v
    s = torch.randint(20, 1500, (B, L), generator=g).float() * v
    return dt, d, s, lengths


def _padding_is_zero(x, lengths):
    v = torch.arange(x.shape[1])[None, :] < lengths[:, None]
    return bool((x[~v] == 0).all())


def test_delay_never_makes_a_packet_arrive_before_it_was_sent():
    # NOTE: an earlier version asserted "queueing never shortens a flow". That
    # is physically false -- if the queue drains, the last packet waits less
    # than the first and the observed span shrinks by up to the first packet's
    # delay. It only passed before because of the seed. The true invariants are
    # causality (arrival >= send, given a non-negative delay) and FIFO order.
    torch.manual_seed(1)
    dt, d, s, n = _batch()
    v = torch.arange(dt.shape[1])[None, :] < n[:, None]
    q = torch.rand_like(dt) * 0.05                         # any non-negative delay process
    out = A._apply_delay(dt, q, v)
    assert (out >= 0).all(), "FIFO: a packet cannot overtake its predecessor"
    sent = torch.cumsum(dt, 1)
    arrived = sent[:, :1] + q[:, :1] + (torch.cumsum(out, 1) - out[:, :1])
    assert (arrived[v] >= sent[v] - 1e-6).all(), "no packet arrives before it was sent"
    assert _padding_is_zero(out, n)


def test_queueing_process_is_non_negative_and_padding_safe():
    torch.manual_seed(1)
    dt, d, s, n = _batch()
    out = A.queueing(dt, n, load=torch.full((dt.shape[0],), 0.8))
    assert (out >= 0).all() and _padding_is_zero(out, n)


def test_jitter_preserves_length_and_non_negativity():
    torch.manual_seed(2)
    dt, d, s, n = _batch()
    out = A.jitter(dt, n, sigma_s=torch.full((dt.shape[0],), 0.01))
    assert out.shape == dt.shape and (out >= 0).all() and _padding_is_zero(out, n)


def test_ar1_matrix_matches_the_recurrence():
    L, a, c = 12, 0.85, 0.15
    e = torch.rand(3, L, dtype=torch.double)
    q = e @ A._ar1_matrix(L, a, c, e.device, e.dtype).T
    ref = e.clone()
    for k in range(1, L):
        ref[:, k] = a * ref[:, k - 1] + c * e[:, k]
    assert torch.allclose(q, ref, atol=1e-12)


def test_loss_keeps_an_in_order_subset_and_conserves_elapsed_time():
    torch.manual_seed(3)
    dt, d, s, n = _batch()
    B = dt.shape[0]
    dt2, d2, s2, n2 = A.loss(dt, d, s, n, p_enter=torch.full((B,), 0.2),
                             p_leave=torch.full((B,), 0.5))
    assert (n2 <= n).all() and (n2 >= torch.clamp(n, max=4)).all()
    assert (n2 < n).any(), "a 20% burst-loss rate should drop something"
    for i in range(B):
        a, b = s[i, :n[i]].tolist(), s2[i, :n2[i]].tolist()
        it = iter(a)
        assert all(x in it for x in b), "survivors must be an in-order subsequence"
        # the last surviving packet arrives no later than the flow's last packet
        assert dt2[i, :n2[i]].sum() <= dt[i, :n[i]].sum() + 1e-5
    assert (dt2 >= 0).all() and _padding_is_zero(dt2, n2)


def test_rate_is_exactly_multiplicative():
    dt, d, s, n = _batch()
    out = A.rate(dt, n, factor=torch.full((dt.shape[0],), 2.0))
    assert torch.allclose(out, dt * 2.0)


def test_crop_is_a_contiguous_window_with_clock_reset():
    torch.manual_seed(4)
    dt, d, s, n = _batch(L=32)
    dt2, d2, s2, n2 = A.crop(dt, d, s, n, min_frac=0.3)
    for i in range(dt.shape[0]):
        a, b = s[i, :n[i]].tolist(), s2[i, :n2[i]].tolist()
        assert any(a[j:j + len(b)] == b for j in range(len(a) - len(b) + 1))
        if n[i] >= 16:
            assert dt2[i, 0] == 0.0


def test_prefix_truncates_and_zero_pads():
    dt, d, s, n = _batch()
    k = torch.full_like(n, 5)
    dt2, d2, s2, n2 = A.prefix(dt, d, s, n, k)
    assert (n2 == torch.clamp(n, max=5)).all()
    assert _padding_is_zero(dt2, n2) and _padding_is_zero(s2, n2)


def test_composed_augment_keeps_the_shape_contract():
    torch.manual_seed(5)
    dt, d, s, n = _batch()
    dt2, d2, s2, n2 = A.augment(dt, d, s, n, strength=1.0)
    assert dt2.shape == dt.shape and (dt2 >= 0).all() and (n2 >= 1).all()
    for x in (dt2, d2, s2):
        assert _padding_is_zero(x, n2)
