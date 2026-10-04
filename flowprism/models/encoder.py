"""The flow encoder.

    packets -> [ mixer block x n, FiLM(context) ] -> pool -> (+ stats) -> embedding -> head
                            ^
                    context (path estimate from the first packets, validity-masked)

The context estimate modulates the *trunk* and never reaches the head.  That
distinction is the point.  Concatenating context onto the embedding gives the
classifier a direct path from "this path is slow" to "therefore this is
video" -- the shortcut this project exists to avoid.  FiLM instead lets the
trunk re-normalise the packet sequence by what the path did.  Whether that
works is not asserted here: `context_mode` also offers "concat" and "none" so
it can be measured (`scripts/ablate.py`), and the domain probe checks what
the embedding still knows about the capture condition.

Two parallel inputs:
  sequence  the first <=32 packets as (size, direction, gap) tokens -- what the
            mixer reads.  Mixer = continuous-time SSM (the claim) or causal
            attention with time-aware RoPE (the controlled alternative).
  stats     optional flow-level statistics (CESNET: packet-size / gap
            histograms and whole-flow totals).  Fused at pooling, NOT routed
            through FiLM -- FiLM's job is to condition information out, so
            sending discriminative features through it would destroy them.
            These describe the finished flow, so a model using them is a
            flow-end classifier; the streaming model runs without them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..features.extract import N_CONTEXT, N_TOKEN_FEATURES
from .rope import CausalSelfAttention
from .ssm import S4D


@dataclass
class EncoderConfig:
    d_model: int = 64
    d_state: int = 4
    n_layers: int = 3
    chunk: int = 16
    d_embed: int = 128
    d_proj: int = 64
    d_context: int = 64
    n_classes: int = 17
    dropout: float = 0.1
    context_mode: str = "film"      # "film" | "concat" | "none"
    use_measured_dt: bool = True    # False = the uniform-sampling ablation
    discretization: str = "zoh"     # "zoh" | "impulse" -- see models/ssm.py
    mixer: str = "ssm"              # "ssm" | "attn"
    n_heads: int = 4
    attn_pos: str = "rope_time"     # "sinusoidal" | "rope_index" | "rope_time"
    n_token_features: int = N_TOKEN_FEATURES
    n_context: int = N_CONTEXT
    n_stats: int = 0                # 0 disables the statistics stream
    d_stats: int = 192

    def to_dict(self):
        return asdict(self)


class ContextEncoder(nn.Module):
    """Consumes value AND validity: "no RTT reading" is not "RTT of zero"."""

    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * cfg.n_context, cfg.d_context), nn.GELU(),
            nn.Linear(cfg.d_context, cfg.d_context), nn.GELU())

    def forward(self, ctx, mask):
        return self.net(torch.cat([ctx * mask, mask], dim=-1))


class StatsEncoder(nn.Module):
    """A projection, not a feature learner: the statistics are already hand-built.
    Residual, because a GBDT on these features alone is a strong baseline."""

    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.inp = nn.Linear(cfg.n_stats, cfg.d_stats)
        self.body = nn.Sequential(
            nn.LayerNorm(cfg.d_stats), nn.Linear(cfg.d_stats, 2 * cfg.d_stats), nn.GELU(),
            nn.Dropout(cfg.dropout), nn.Linear(2 * cfg.d_stats, cfg.d_stats))
        self.out_norm = nn.LayerNorm(cfg.d_stats)

    def forward(self, stats):
        h = self.inp(stats)
        return self.out_norm(h + self.body(h))


class MixerBlock(nn.Module):
    """Pre-norm residual block; FiLM is applied to the normalised input."""

    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.norm = nn.LayerNorm(cfg.d_model)
        self.kind = cfg.mixer
        if cfg.mixer == "ssm":
            self.ssm = S4D(cfg.d_model, cfg.d_state, use_measured_dt=cfg.use_measured_dt,
                           discretization=cfg.discretization)
        else:
            self.attn = CausalSelfAttention(cfg.d_model, cfg.n_heads, cfg.dropout, cfg.attn_pos)
        self.chunk = cfg.chunk
        self.gate = nn.Linear(cfg.d_model, 2 * cfg.d_model)   # GLU channel mixing
        self.out = nn.Linear(cfg.d_model, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def _mix(self, h):
        a, b = self.gate(h).chunk(2, dim=-1)
        return self.out(a * torch.sigmoid(b))

    def _modulate(self, h, film):
        if film is None:
            return h
        gamma, beta = film
        return h * (1 + gamma.unsqueeze(-2)) + beta.unsqueeze(-2) if h.dim() == 3 \
            else h * (1 + gamma) + beta

    def forward(self, x, dt, film=None):
        h = self._modulate(self.norm(x), film)
        y = self.ssm(h, dt, chunk=self.chunk) if self.kind == "ssm" else self.attn(h, dt)
        return x + self.drop(self._mix(y))

    def step(self, x_t, dt_t, state, film=None):
        y, state = self.ssm.step(self._modulate(self.norm(x_t), film), dt_t, state)
        return x_t + self._mix(y), state


class FlowEncoder(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Linear(cfg.n_token_features, cfg.d_model)
        self.blocks = nn.ModuleList(MixerBlock(cfg) for _ in range(cfg.n_layers))
        self.norm = nn.LayerNorm(cfg.d_model)
        if cfg.context_mode != "none":
            self.ctx_enc = ContextEncoder(cfg)
        if cfg.context_mode == "film":
            self.film = nn.ModuleList(
                nn.Linear(cfg.d_context, 2 * cfg.d_model) for _ in range(cfg.n_layers))
            for lin in self.film:
                # Zero-init: training starts as an unconditioned model and only
                # learns to use context if doing so lowers the loss.
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)
        if cfg.n_stats > 0:
            self.stats_enc = StatsEncoder(cfg)
        pool_dim = (4 * cfg.d_model + (cfg.d_context if cfg.context_mode == "concat" else 0)
                    + (cfg.d_stats if cfg.n_stats > 0 else 0))
        self.head = nn.Sequential(nn.Linear(pool_dim, cfg.d_embed), nn.GELU(),
                                  nn.Linear(cfg.d_embed, cfg.d_embed))
        self.proj = nn.Sequential(  # contrastive projection, discarded at inference
            nn.Linear(cfg.d_embed, cfg.d_proj), nn.GELU(), nn.Linear(cfg.d_proj, cfg.d_proj))
        self.classifier = nn.Linear(cfg.d_embed, cfg.n_classes)

    # -- helpers -----------------------------------------------------------
    def _films(self, ctx, mask):
        if self.cfg.context_mode != "film":
            return [None] * self.cfg.n_layers
        c = self.ctx_enc(ctx, mask)
        return [tuple(f(c).chunk(2, dim=-1)) for f in self.film]

    @staticmethod
    def _pool(h, lengths):
        """mean / std / max / last.  All four have O(1) running accumulators, so
        the streaming recurrence reproduces them exactly without keeping past
        states -- which is why they are used instead of attention pooling.
        mean alone throws away burstiness (a steady 500 B flow and one
        alternating 50/950 B have the same mean); std and max keep it."""
        mask = torch.arange(h.shape[1], device=h.device)[None, :] < lengths[:, None]
        m = mask.unsqueeze(-1).to(h.dtype)
        n = m.sum(1).clamp(min=1)
        mean = (h * m).sum(1) / n
        std = ((h * h * m).sum(1) / n - mean * mean).clamp(min=1e-6).sqrt()
        mx = torch.nan_to_num(h.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values,
                              neginf=0.0)
        last = h[torch.arange(h.shape[0], device=h.device), (lengths - 1).clamp(min=0)]
        return torch.cat([mean, std, mx, last], dim=-1)

    def _head(self, pooled, ctx, mask, stats):
        if self.cfg.context_mode == "concat":
            pooled = torch.cat([pooled, self.ctx_enc(ctx, mask)], dim=-1)
        if self.cfg.n_stats > 0:
            if stats is None:
                raise ValueError("cfg.n_stats > 0 but no stats were passed")
            pooled = torch.cat([pooled, self.stats_enc(stats)], dim=-1)
        return F.normalize(self.head(pooled), dim=-1)

    # -- full-sequence forward --------------------------------------------
    def encode(self, tokens, dt, lengths, ctx, mask, stats=None):
        x = self.embed(tokens)
        for blk, f in zip(self.blocks, self._films(ctx, mask)):
            x = blk(x, dt, f)
        return self._head(self._pool(self.norm(x), lengths), ctx, mask, stats)

    def forward(self, tokens, dt, lengths, ctx, mask, stats=None):
        """(z, contrastive projection, logits).  z is the L2-normalised embedding."""
        z = self.encode(tokens, dt, lengths, ctx, mask, stats)
        return z, F.normalize(self.proj(z), dim=-1), self.classifier(z)

    # -- streaming (SSM only) ----------------------------------------------
    @torch.no_grad()
    def stream_init(self, batch: int, ctx, mask, device=None):
        """Per-flow state.  Constant in sequence length -- that is the point."""
        if self.cfg.mixer != "ssm":
            raise ValueError("streaming needs the recurrent (SSM) mixer")
        return {
            "films": self._films(ctx, mask), "ctx": ctx, "mask": mask,
            "ssm": [b.ssm.init_state(batch, device=device) for b in self.blocks],
            "sum": torch.zeros(batch, self.cfg.d_model, device=device),
            "sumsq": torch.zeros(batch, self.cfg.d_model, device=device),
            "max": torch.full((batch, self.cfg.d_model), float("-inf"), device=device),
            "n": torch.zeros(batch, 1, device=device),
            "last": torch.zeros(batch, self.cfg.d_model, device=device),
        }

    @torch.no_grad()
    def stream_step(self, token_t, dt_t, state, stats=None):
        x = self.embed(token_t)
        new_ssm = []
        for blk, f, st in zip(self.blocks, state["films"], state["ssm"]):
            x, st = blk.step(x, dt_t, st, f)
            new_ssm.append(st)
        h = self.norm(x)
        state["ssm"] = new_ssm
        state["sum"] = state["sum"] + h
        state["sumsq"] = state["sumsq"] + h * h
        state["max"] = torch.maximum(state["max"], h)
        state["n"] = state["n"] + 1
        state["last"] = h
        mean = state["sum"] / state["n"]
        std = (state["sumsq"] / state["n"] - mean * mean).clamp(min=1e-6).sqrt()
        pooled = torch.cat([mean, std, state["max"], h], dim=-1)
        return self._head(pooled, state["ctx"], state["mask"], stats), state

    # -- deployment accounting ---------------------------------------------
    def state_bytes(self) -> int:
        """fp32 bytes of per-flow inference state.  Independent of flow length."""
        per = sum(2 * b.ssm.H * b.ssm.N for b in self.blocks)   # complex state: re + im
        per += 4 * self.cfg.d_model + 1                          # sum, sumsq, max, last, n
        return per * 4

    def kv_cache_bytes(self, seq_len: int) -> int:
        """fp32 KV cache a causal attention mixer of the same width needs at seq_len."""
        return 2 * self.cfg.n_layers * seq_len * self.cfg.d_model * 4

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
