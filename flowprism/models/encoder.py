"""The flow encoder.

Shape of the argument, in one place:

  tokens ---> [ SSM block x n ] ---> pool ---> embedding ---> prototypes
                    ^
                    |  FiLM(gamma, beta)
              context estimate

The context estimate modulates the *trunk* and never reaches the head.  That
distinction is the entire point.  Concatenating context onto the embedding
would give the classifier a direct path from "this path is slow" to "therefore
this is video", which is the shortcut this project exists to avoid; FiLM instead
lets the trunk normalise the sequence representation by what the path did and
throw the path away.  Whether that actually works is not asserted here -- it is
measured by the domain probe in `flowprism.eval.probe`, and `context_mode`
exists so "none" and "concat" can be run as controls.

The context encoder consumes value AND validity together.  A field that could
not be measured is not a zero; the mask says so, and the model can learn a
different behaviour for "no RTT reading" than for "RTT reading of zero".
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import torch
import torch.nn as nn

from ..features.extract import N_CONTEXT, N_TOKEN_FEATURES
from .ssm import S4D


class SinusoidalPE(nn.Module):
    """Index positions for the attention mixer. The SSM needs none -- it
    discretises by the measured gap instead, which is the architectural claim."""

    def __init__(self, d_model, max_len=1024):
        super().__init__()
        import math as _m
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-_m.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):
        return x + self.pe[: x.shape[1]].unsqueeze(0)


@dataclass
class EncoderConfig:
    d_model: int = 64
    d_state: int = 8
    n_layers: int = 4
    chunk: int = 16
    d_embed: int = 128
    d_proj: int = 64
    d_context: int = 64
    n_classes: int = 9
    dropout: float = 0.1
    context_mode: str = "film"      # "film" | "concat" | "none"
    use_measured_dt: bool = True    # False = the uniform-sampling ablation
    n_token_features: int = N_TOKEN_FEATURES
    n_context: int = N_CONTEXT
    # Statistics stream. 0 disables it, which is the original single-stream
    # architecture and what every simulated-corpus run used.
    #
    # Why it exists: scripts/diagnose_real.py showed a gradient-boosted tree on
    # 21 hand-built flow statistics beating this encoder by 19-28 points on real
    # traffic. Aggregate statistics carry signal the per-packet SSM was never
    # given -- the sequence path sees 30 packets of local shape, but nothing
    # tells it the flow moved 4 MB over 11 seconds. This is a second, parallel
    # path fused at pooling.
    #
    # It deliberately does NOT go through the FiLM context path: FiLM's entire
    # job is to condition information *out* of the representation, so routing
    # discriminative features through it would destroy them.
    n_stats: int = 0
    d_stats: int = 64
    # Sequence mixer: "ssm" (S4D, the project's argument) or "attn" (causal
    # self-attention). Swapping ONLY this is the controlled comparison -- tokens,
    # statistics stream, pooling, head, loss, data and training budget are then
    # byte-identical, so any accuracy difference is attributable to the mixer
    # and nothing else. Comparing against a separately-written Transformer
    # baseline would confound the mixer with a dozen implementation choices.
    mixer: str = "ssm"
    n_heads: int = 4

    # ---- optional components, each independently ablatable ----------------
    # Every one of these is OFF by default so that every number produced before
    # it existed stays reproducible, and so that `scripts/ablate.py` can turn
    # them on one at a time. A component that cannot be switched off cannot be
    # shown to be worth its complexity.
    fusion: str = "concat"       # "concat" | "gated" | "moe"
    n_experts: int = 4           # MoE only
    moe_top_k: int = 2           # MoE only
    head_type: str = "linear"    # "linear" | "arcface"
    arc_scale: float = 30.0
    arc_margin: float = 0.2
    n_aux_classes: int = 0       # >0 enables the coarse/auxiliary label head
    n_domains: int = 0           # >0 enables the gradient-reversal domain head
    grl_lambda: float = 0.0      # adversarial strength (0 = head present but inert)

    def to_dict(self):
        return asdict(self)


class StatsEncoder(nn.Module):
    """Aggregate flow statistics -> a dense vector fused at pooling time.

    Small on purpose: the statistics are already hand-built and low-dimensional,
    so this is a projection, not a feature learner. Its job is to make the
    information *available*, since the sequence path structurally cannot see it.
    """

    def __init__(self, cfg: "EncoderConfig"):
        super().__init__()
        self.inp = nn.Linear(cfg.n_stats, cfg.d_stats)
        self.body = nn.Sequential(
            nn.LayerNorm(cfg.d_stats),
            nn.Linear(cfg.d_stats, 2 * cfg.d_stats), nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(2 * cfg.d_stats, cfg.d_stats),
        )
        self.out_norm = nn.LayerNorm(cfg.d_stats)

    def forward(self, stats):
        h = self.inp(stats)
        return self.out_norm(h + self.body(h))   # residual: GBDT on these alone
                                                 # reaches 71.6%, so preserve them


class GradientReversal(torch.autograd.Function):
    """Identity forward, sign-flipped gradient backward (Ganin et al., DANN).

    Why this is here rather than as decoration: the domain probe in
    `scripts/probe_real.py` MEASURED +5.9 points of residual device information
    in the embedding on MIRAGE. FiLM conditions the nuisance variable into the
    trunk, but nothing in the loss ever *penalises* the encoder for keeping it.
    This does: a discriminator is trained to predict the nuisance factor, and
    the reversed gradient trains the encoder to defeat it. Invariance stops
    being a hoped-for side effect and becomes an explicit training objective.
    """

    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lambd * grad, None


def grad_reverse(x, lambd: float):
    return GradientReversal.apply(x, lambd)


class GatedFusion(nn.Module):
    """Per-flow soft gate over the two streams instead of a plain concatenation.

    Motivation, from measurement rather than taste: a GBDT on aggregate
    statistics alone reaches 71.6% on this corpus, and the same GBDT given the
    packet sequence too reaches 80.8%. The two streams therefore carry
    *different* information, and how much each is worth varies by class -- a
    navigation app is a timing story (periodic polling), a bulk transfer is a
    volume story. A fixed concatenation forces the head to learn that
    allocation implicitly and identically for every flow.

    The honest counter-argument, which an interviewer should be expected to
    raise: concat followed by an MLP can already represent any gating, so this
    adds no representational power. Two real benefits remain, and they are the
    reasons to keep it only if the ablation supports it:
      1. inductive bias -- the model starts from "choose between streams"
         rather than having to discover it;
      2. interpretability -- the gate is a scalar per flow per stream, so
         "which stream decided this?" becomes a number you can report per class
         instead of a guess.
    """

    def __init__(self, d_seq: int, d_stat: int, d_out: int):
        super().__init__()
        self.p_seq = nn.Linear(d_seq, d_out)
        self.p_stat = nn.Linear(d_stat, d_out)
        self.gate = nn.Sequential(
            nn.Linear(d_seq + d_stat, d_out), nn.GELU(), nn.Linear(d_out, 2))
        self.norm = nn.LayerNorm(d_out)

    def forward(self, seq, stat):
        w = torch.softmax(self.gate(torch.cat([seq, stat], -1)), dim=-1)
        fused = w[:, :1] * self.p_seq(seq) + w[:, 1:] * self.p_stat(stat)
        return self.norm(fused), w


class ContextEncoder(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * cfg.n_context, cfg.d_context), nn.GELU(),
            nn.Linear(cfg.d_context, cfg.d_context), nn.GELU(),
        )

    def forward(self, ctx, mask):
        return self.net(torch.cat([ctx * mask, mask], dim=-1))


class SSMBlock(nn.Module):
    """Pre-norm residual block; FiLM is applied to the normalised input."""

    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.norm = nn.LayerNorm(cfg.d_model)
        self.mixer = cfg.mixer
        if cfg.mixer == "ssm":
            self.ssm = S4D(cfg.d_model, cfg.d_state, use_measured_dt=cfg.use_measured_dt)
        else:
            # Causal so it can do the same incremental / early-exit classification
            # the recurrence can; a bidirectional encoder would need the whole
            # flow before emitting anything, which is a different capability.
            self.attn = nn.MultiheadAttention(cfg.d_model, cfg.n_heads,
                                              dropout=cfg.dropout, batch_first=True)
            self.pe = SinusoidalPE(cfg.d_model)
        self.chunk = cfg.chunk
        self.gate = nn.Linear(cfg.d_model, 2 * cfg.d_model)
        self.out = nn.Linear(cfg.d_model, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def _mix(self, h):
        a, b = self.gate(h).chunk(2, dim=-1)
        return self.out(a * torch.sigmoid(b))

    def _seq(self, h, dt):
        if self.mixer == "ssm":
            return self.ssm(h, dt, chunk=self.chunk)
        L = h.shape[1]
        q = self.pe(h)
        causal = torch.triu(torch.ones(L, L, device=h.device, dtype=torch.bool), 1)
        out, _ = self.attn(q, q, q, attn_mask=causal, need_weights=False)
        return out

    def forward(self, x, dt, film=None):
        h = self.norm(x)
        if film is not None:
            gamma, beta = film
            h = h * (1 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        return x + self.drop(self._mix(self._seq(h, dt)))

    def step(self, x_t, dt_t, state, film=None):
        h = self.norm(x_t)
        if film is not None:
            gamma, beta = film
            h = h * (1 + gamma) + beta
        y, state = self.ssm.step(h, dt_t, state)
        return x_t + self._mix(y), state


class FlowEncoder(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Linear(cfg.n_token_features, cfg.d_model)
        self.blocks = nn.ModuleList(SSMBlock(cfg) for _ in range(cfg.n_layers))
        self.norm = nn.LayerNorm(cfg.d_model)

        if cfg.context_mode != "none":
            self.ctx_enc = ContextEncoder(cfg)
        if cfg.context_mode == "film":
            self.film = nn.ModuleList(
                nn.Linear(cfg.d_context, 2 * cfg.d_model) for _ in range(cfg.n_layers))
            for lin in self.film:  # start as identity so training begins unconditioned
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)

        if cfg.n_stats > 0:
            self.stats_enc = StatsEncoder(cfg)

        seq_dim = 4 * cfg.d_model + (cfg.d_context if cfg.context_mode == "concat" else 0)
        self.gated = (cfg.fusion == "gated" and cfg.n_stats > 0)
        self.moe = (cfg.fusion == "moe" and cfg.n_stats > 0)
        if self.gated:
            self.fuse = GatedFusion(seq_dim, cfg.d_stats, cfg.d_embed)
            pool_dim = cfg.d_embed
        elif self.moe:
            from .heads import MoEFusion
            self.fuse = MoEFusion(seq_dim + cfg.d_stats, cfg.d_embed,
                                  n_experts=cfg.n_experts, top_k=cfg.moe_top_k,
                                  dropout=cfg.dropout)
            pool_dim = cfg.d_embed
        else:
            pool_dim = seq_dim + (cfg.d_stats if cfg.n_stats > 0 else 0)
        self.head = nn.Sequential(
            nn.Linear(pool_dim, cfg.d_embed), nn.GELU(),
            nn.Linear(cfg.d_embed, cfg.d_embed),
        )
        self.proj = nn.Sequential(  # contrastive projection, discarded at inference
            nn.Linear(cfg.d_embed, cfg.d_proj), nn.GELU(),
            nn.Linear(cfg.d_proj, cfg.d_proj),
        )
        if cfg.head_type == "arcface":
            from .heads import ArcFaceHead
            self.classifier = ArcFaceHead(cfg.d_embed, cfg.n_classes,
                                          scale=cfg.arc_scale, margin=cfg.arc_margin)
        else:
            self.classifier = nn.Linear(cfg.d_embed, cfg.n_classes)

        # Auxiliary coarse-label head. CESNET labels every flow twice -- a fine
        # service (102 classes) and a coarse category (17). Supervising both
        # shares statistical strength across the long tail: a rare service still
        # contributes gradient to its category. Motivated by a measured gap --
        # macro-F1 79.1 against 84.6 accuracy means the rare classes are where
        # the loss is. Counter-argument to be ready for: this helps only if the
        # taxonomy is consistent; an app whose category is mislabelled now
        # injects conflicting gradient into two heads instead of one.
        self.aux_head = (nn.Linear(cfg.d_embed, cfg.n_aux_classes)
                         if cfg.n_aux_classes > 0 else None)

        # Domain discriminator behind a gradient-reversal layer.
        self.domain_head = (nn.Sequential(
            nn.Linear(cfg.d_embed, cfg.d_embed // 2), nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_embed // 2, cfg.n_domains))
            if cfg.n_domains > 0 else None)

    # -- helpers -----------------------------------------------------------
    def _films(self, ctx, mask):
        if self.cfg.context_mode != "film":
            return [None] * self.cfg.n_layers, None
        c = self.ctx_enc(ctx, mask)
        return [tuple(f(c).chunk(2, dim=-1)) for f in self.film], c

    def _pool(self, h, lengths):
        """mean / std / max / last over the sequence.

        Every one of these four is computable from O(1) running accumulators
        (sum, sum-of-squares, running max, last value), which is why they are
        used instead of attention pooling: the streaming recurrence in
        `stream_step` reproduces them exactly without retaining past states,
        so the constant-per-flow-memory claim survives. `tests/test_encoder.py`
        asserts the two paths agree.

        mean alone throws away burstiness -- a steady 500 B/packet flow and one
        alternating 50/950 have identical means. std and max are what separate
        them, and burstiness is exactly the signal that distinguishes streaming
        from interactive traffic.
        """
        mask = (torch.arange(h.shape[1], device=h.device)[None, :] < lengths[:, None])
        m = mask.unsqueeze(-1).to(h.dtype)
        n = m.sum(1).clamp(min=1)
        mean = (h * m).sum(1) / n
        var = ((h * h) * m).sum(1) / n - mean * mean
        std = var.clamp(min=1e-6).sqrt()
        mx = h.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values
        mx = torch.nan_to_num(mx, neginf=0.0)
        last = h[torch.arange(h.shape[0], device=h.device), (lengths - 1).clamp(min=0)]
        return torch.cat([mean, std, mx, last], dim=-1)

    # -- full-sequence forward --------------------------------------------
    def encode(self, tokens, dt, lengths, ctx, mask, stats=None):
        x = self.embed(tokens)
        films, c = self._films(ctx, mask)
        for blk, f in zip(self.blocks, films):
            x = blk(x, dt, f)
        pooled = self._pool(self.norm(x), lengths)
        if self.cfg.context_mode == "concat":
            pooled = torch.cat([pooled, self.ctx_enc(ctx, mask)], dim=-1)
        self._last_gate = None
        if self.cfg.n_stats > 0:
            if stats is None:
                raise ValueError("cfg.n_stats > 0 but no stats tensor was passed")
            st = self.stats_enc(stats)
            if self.gated:
                pooled, self._last_gate = self.fuse(pooled, st)
            elif self.moe:
                pooled = self.fuse(torch.cat([pooled, st], dim=-1))
            else:
                pooled = torch.cat([pooled, st], dim=-1)
        z = self.head(pooled)
        return nn.functional.normalize(z, dim=-1)

    def forward(self, tokens, dt, lengths, ctx, mask, stats=None, labels=None):
        """Returns (z, projection, logits) plus optional aux/domain logits.

        The extra outputs are returned as a dict rather than more tuple slots so
        that every existing caller -- and every checkpoint written before they
        existed -- keeps working unchanged.
        """
        z = self.encode(tokens, dt, lengths, ctx, mask, stats)
        extras = {}
        if self.moe:
            # Surfaced, not hidden: the loop MUST add this or the router
            # collapses onto one expert and MoE silently becomes a dense layer.
            extras["moe_aux"] = self.fuse.aux_loss
        if self.aux_head is not None:
            extras["aux"] = self.aux_head(z)
        if self.domain_head is not None:
            # Reversed gradient: the discriminator descends its own loss while
            # the encoder ASCENDS it, so the encoder is pushed toward a
            # representation from which the nuisance factor is unrecoverable.
            extras["domain"] = self.domain_head(grad_reverse(z, self.cfg.grl_lambda))
        if self._last_gate is not None:
            extras["gate"] = self._last_gate
        self._extras = extras
        logits = (self.classifier(z, labels) if self.cfg.head_type == "arcface"
                  else self.classifier(z))
        return z, nn.functional.normalize(self.proj(z), dim=-1), logits

    # -- streaming ---------------------------------------------------------
    @torch.no_grad()
    def stream_init(self, batch: int, ctx, mask, device=None):
        """Per-flow state.  Constant in sequence length -- that is the point."""
        films, _ = self._films(ctx, mask)
        return {
            "films": films,
            "ssm": [b.ssm.init_state(batch, device=device) for b in self.blocks],
            "sum": torch.zeros(batch, self.cfg.d_model, device=device),
            "sumsq": torch.zeros(batch, self.cfg.d_model, device=device),
            "max": torch.full((batch, self.cfg.d_model), float("-inf"), device=device),
            "n": torch.zeros(batch, 1, device=device),
            "last": torch.zeros(batch, self.cfg.d_model, device=device),
        }

    @torch.no_grad()
    def stream_step(self, token_t, dt_t, state, ctx=None, mask=None, stats=None):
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
        pooled = torch.cat([mean, std, state["max"], state["last"]], dim=-1)
        if self.cfg.context_mode == "concat":
            pooled = torch.cat([pooled, self.ctx_enc(ctx, mask)], dim=-1)
        if self.cfg.n_stats > 0:
            if stats is None:
                raise ValueError("cfg.n_stats > 0 but no stats tensor was passed")
            pooled = torch.cat([pooled, self.stats_enc(stats)], dim=-1)
        z = nn.functional.normalize(self.head(pooled), dim=-1)
        return z, state

    def state_bytes(self) -> int:
        """Bytes of per-flow state at inference, fp32.  Independent of flow length."""
        per = sum(2 * b.ssm.H * b.ssm.N for b in self.blocks)   # complex => re + im
        per += 4 * self.cfg.d_model + 1              # sum, sumsq, max, last, count
        return per * 4

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
