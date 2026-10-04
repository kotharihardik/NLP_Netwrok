"""Causal self-attention with rotary position embeddings -- indexed by real time.

Why this exists.  The project's architectural claim (ADR 0002) is that packets
are events in *continuous* time, and the SSM uses the measured gap to decide
how much to forget.  The attention baseline it is compared against, as first
written, got positions the NLP way: packet index 0, 1, 2 ... through an
absolute sinusoidal embedding.  That comparison was unfair -- it pitted "SSM +
real time" against "attention + no time" and credited the difference to the
mixer.

Rotary embeddings (RoPE, Su et al. 2021) rotate each query/key pair by an
angle proportional to its position, so the attention score between packets m
and n depends only on (pos_m - pos_n).  Using the arrival *time* in seconds as
the position -- instead of the packet index -- makes that score a function of
the real elapsed time between the two packets:

    score(m, n) = f(q_m, k_n, t_m - t_n)

which is the attention analogue of the SSM discretising by the measured gap.
Two consequences worth stating:
  * a pure propagation-delay shift (every timestamp + c) cannot change any
    attention score -- tested in `tests/test_rope.py`;
  * the frequency ladder mirrors the SSM's pole initialisation: periods
    log-spaced from 10 ms to 100 s (idle keep-alives), the same geometric
    ladder standard RoPE uses over token indices.

Why the shortest period is 10 ms and not 1 ms (a test caught this):
  - CESNET timestamps are quantised to 1 ms, so every arrival time is a whole
    number of milliseconds and a 1 ms-period channel sees phase 0 every time
    -- it aliases to a constant.  Periods must sit well above the Nyquist
    limit of the exporter clock (2 ms).
  - The rotation angle is omega * t in float32.  At t = 300 s a float32 has
    ~30 us of resolution, i.e. 3% of a 1 ms period -- that channel's phase is
    noise for long flows.  At 10 ms it is 0.3%.

Three position modes, so the comparison can be decomposed:
  sinusoidal -- absolute index embedding added to the input (the old baseline)
  rope_index -- RoPE over packet index (is it RoPE that helps?)
  rope_time  -- RoPE over arrival time  (is it *time* that helps?)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def rope_frequencies(n_freq: int, mode: str, t_min: float = 1e-2, t_max: float = 100.0,
                     base: float = 10000.0) -> torch.Tensor:
    if mode == "rope_time":
        periods = torch.logspace(math.log10(t_min), math.log10(t_max), n_freq)
        return 2 * math.pi / periods          # radians per second
    return base ** (-torch.arange(n_freq, dtype=torch.float32) / n_freq)  # radians per index


def apply_rope(x: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """x: (B, H, L, Dh); angle: (B, L, Dh/2).  Rotates consecutive pairs."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = angle.cos().unsqueeze(1), angle.sin().unsqueeze(1)
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


def sinusoidal_table(max_len: int, d_model: int) -> torch.Tensor:
    pe = torch.zeros(max_len, d_model)
    pos = torch.arange(max_len).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class CausalSelfAttention(nn.Module):
    """Causal so it supports the same early decision the recurrence does; a
    bidirectional encoder would need the whole flow before emitting anything."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0,
                 pos: str = "rope_time", max_len: int = 1024):
        super().__init__()
        assert d_model % n_heads == 0 and (d_model // n_heads) % 2 == 0
        self.h, self.dh, self.pos, self.dropout = n_heads, d_model // n_heads, pos, dropout
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        if pos == "sinusoidal":
            self.register_buffer("pe", sinusoidal_table(max_len, d_model), persistent=False)
        else:
            self.register_buffer("omega", rope_frequencies(self.dh // 2, pos), persistent=False)

    def forward(self, x: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        if self.pos == "sinusoidal":
            x = x + self.pe[:L].unsqueeze(0)
        q, k, v = self.qkv(x).view(B, L, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        if self.pos != "sinusoidal":
            where = (torch.cumsum(dt, dim=1) if self.pos == "rope_time"
                     else torch.arange(L, device=x.device, dtype=x.dtype).expand(B, L))
            ang = where.unsqueeze(-1) * self.omega
            q, k = apply_rope(q, ang), apply_rope(k, ang)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(B, L, D))
