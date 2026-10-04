"""Diagonal state-space layer, discretised by measured inter-packet time.

Why this and not attention, in the order the reasons actually matter:

1.  Packets are events in continuous time, not a uniform sequence.  An SSM is
    defined in continuous time and *discretised* by a step size, so setting that
    step to the measured inter-arrival gap makes the state decay by exactly as
    much real time as elapsed.  Every other architecture flattens the sequence
    and passes the gap in as one more input channel, which is a strictly weaker
    way to say the same thing.  `use_measured_dt=False` (`--measured-dt 0`)
    turns this off so the claim is measured rather than asserted.

2.  The poles are complex, not real.  Almost every signature here is *periodic*
    -- a 60 fps cloud-gaming frame clock, a 90 Hz XR frame clock, a 30 Hz game
    tick, a four-second segment cadence.  A real diagonal pole is a leaky
    integrator and can only match a decay rate; a complex pole is a damped
    oscillator with a natural frequency, so the model can learn a resonator
    tuned to 60 Hz.  Initialisation puts the frequencies log-uniformly across
    0.016-80 Hz, which is the band those cadences actually live in.

3.  Inference carries d_state x n_layers numbers per flow and nothing else,
    which is what makes tracking many concurrent flows a memory question with a
    good answer.

Implementation notes.  Complex arithmetic is done on explicit real/imaginary
pairs rather than torch.complex: ONNX has no complex tensor type, and export to
onnxruntime is a hard requirement here.  Training uses a chunked associative
scan (parallel inside a chunk, sequential across chunks) which keeps peak memory
at O(B x chunk x H x N) instead of O(B x L x H x N); inference uses the plain
recurrence.  `tests/test_ssm.py` asserts the two agree.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _cmul(ar, ai, br, bi):
    return ar * br - ai * bi, ar * bi + ai * br


def _cdiv(ar, ai, br, bi, eps: float = 1e-8):
    den = br * br + bi * bi + eps
    return (ar * br + ai * bi) / den, (ai * br - ar * bi) / den


def associative_scan(a_re, a_im, b_re, b_im):
    """x_k = a_k * x_{k-1} + b_k over dim 1, by doubling.

    The combine operator (a1,b1) o (a2,b2) = (a1 a2, a2 b1 + b2) is associative
    and involves no division, so unlike the cumulative-product-and-divide
    formulation it does not blow up when the a's decay hard -- which they do,
    since |a| = exp(-Re(A) dt) and dt can be seconds.
    """
    L = a_re.shape[1]
    steps = int(math.ceil(math.log2(L))) if L > 1 else 0
    for i in range(steps):
        d = 1 << i
        sa_re = F.pad(a_re[:, :-d], (0, 0, 0, 0, d, 0), value=1.0)
        sa_im = F.pad(a_im[:, :-d], (0, 0, 0, 0, d, 0), value=0.0)
        sb_re = F.pad(b_re[:, :-d], (0, 0, 0, 0, d, 0), value=0.0)
        sb_im = F.pad(b_im[:, :-d], (0, 0, 0, 0, d, 0), value=0.0)
        pb_re, pb_im = _cmul(a_re, a_im, sb_re, sb_im)
        b_re, b_im = b_re + pb_re, b_im + pb_im
        a_re, a_im = _cmul(a_re, a_im, sa_re, sa_im)
    return a_re, a_im, b_re, b_im


class S4D(nn.Module):
    """One diagonal SSM layer.  B is fixed at 1 and C is learned (S4D convention)."""

    def __init__(self, d_model: int, d_state: int = 16,
                 dt_min: float = 2e-5, dt_max: float = 8.0,
                 tau_min_s: float = 0.008, tau_max_s: float = 12.0,
                 f_min_hz: float = 0.016, f_max_hz: float = 80.0,
                 use_measured_dt: bool = True, discretization: str = "zoh"):
        super().__init__()
        self.H, self.N = d_model, d_state
        self.dt_min, self.dt_max = dt_min, dt_max
        self.use_measured_dt = use_measured_dt
        if discretization not in ("zoh", "impulse"):
            raise ValueError(discretization)
        self.discretization = discretization

        # Poles spread log-uniformly over physically meaningful time constants
        # and frequencies, rather than the generic S4D-Lin initialisation: 8 ms
        # to 12 s covers an ACK round trip up to a video segment period, and
        # 0.016-80 Hz covers a four-second segment cadence up to a 90 Hz XR
        # frame clock.
        #
        # The grid is laid out over all d_model x d_state poles rather than
        # repeated per channel.  Repeating gives every channel the same d_state
        # starting points, which at small d_state means the model begins with
        # only a handful of distinct timescales in the entire layer; tiling
        # across channels keeps the full range covered however narrow the state is.
        n_pole = d_model * d_state
        tau = torch.exp(torch.linspace(math.log(tau_min_s), math.log(tau_max_s), n_pole))
        freq = torch.exp(torch.linspace(math.log(f_min_hz), math.log(f_max_hz), n_pole))
        perm = torch.randperm(n_pole)  # decorrelate tau from freq across poles
        self.log_neg_re = nn.Parameter(torch.log(1.0 / tau).reshape(d_model, d_state))
        self.im = nn.Parameter((2 * math.pi * freq[perm]).reshape(d_model, d_state))

        self.C_re = nn.Parameter(torch.randn(d_model, d_state) * d_state ** -0.5)
        self.C_im = nn.Parameter(torch.randn(d_model, d_state) * d_state ** -0.5)
        self.D = nn.Parameter(torch.ones(d_model))
        # per-channel rescaling of the measured gap: the same wire-clock feeds
        # channels that care about milliseconds and channels that care about seconds
        self.log_dt_scale = nn.Parameter(torch.zeros(d_model))

    # -- discretisation ----------------------------------------------------
    def _effective_dt(self, dt, B, L, device, dtype):
        if self.use_measured_dt:
            d = dt.unsqueeze(-1) * torch.exp(self.log_dt_scale).view(1, 1, -1)
        else:
            # ablation: pretend the sequence is uniformly sampled
            d = torch.exp(self.log_dt_scale).view(1, 1, -1).expand(B, L, self.H)
        return d.clamp(self.dt_min, self.dt_max)

    def _discretise(self, dtc):
        """Abar = exp(A dt) in both modes.  Bbar differs:

        zoh      Bbar = (Abar - 1) / A  ~= dt for small dt.  Zero-order hold
                 assumes the input is a signal HELD constant over the step, so
                 its weight grows with the step.  Right for sampled signals.
        impulse  Bbar = 1.  Impulse invariance: each packet is an instantaneous
                 event, so the state first decays for the elapsed dt, then
                 takes the packet at full weight -- the exact solution of the
                 continuous system driven by Dirac impulses at the arrival
                 times.  Under ZOH a packet that arrives 0 ms after its
                 predecessor gets weight ~dt_min = 2e-5, i.e. is nearly
                 invisible; on CESNET's millisecond clock that is ~half of
                 all packets.
        """
        re = -torch.exp(self.log_neg_re)                      # (H, N), < 0 => stable
        im = self.im
        dt = dtc.unsqueeze(-1)                                # (B, L, H, 1)
        ang = im.view(1, 1, self.H, self.N) * dt
        mag = torch.exp(re.view(1, 1, self.H, self.N) * dt)
        dA_re, dA_im = mag * torch.cos(ang), mag * torch.sin(ang)
        if self.discretization == "impulse":
            return dA_re, dA_im, torch.ones_like(dA_re), torch.zeros_like(dA_im)
        dB_re, dB_im = _cdiv(dA_re - 1.0, dA_im,
                             re.view(1, 1, self.H, self.N).expand_as(dA_re),
                             im.view(1, 1, self.H, self.N).expand_as(dA_im))
        return dA_re, dA_im, dB_re, dB_im

    def _project(self, x_re, x_im, u):
        y = 2.0 * (self.C_re.view(1, 1, self.H, self.N) * x_re
                   - self.C_im.view(1, 1, self.H, self.N) * x_im).sum(-1)
        return y + self.D.view(1, 1, -1) * u

    # -- parallel path (training) -----------------------------------------
    def _chunk(self, u_c, dt_c, carry_re, carry_im):
        """One chunk: discretise, scan, fold in the incoming state, project.

        Projecting *inside* the chunk is what keeps this tractable.  The SSM
        state is (batch, len, d_model, d_state); carrying it across the whole
        sequence to project at the end costs d_state times more activation
        memory than the output y needs, and autograd retains all of it.
        """
        B, C, _ = u_c.shape
        dtc = self._effective_dt(dt_c, B, C, u_c.device, u_c.dtype)
        dA_re, dA_im, dB_re, dB_im = self._discretise(dtc)
        uc = u_c.unsqueeze(-1)
        ca_re, ca_im, cb_re, cb_im = associative_scan(
            dA_re, dA_im, dB_re * uc, dB_im * uc)
        inj_re, inj_im = _cmul(ca_re, ca_im,
                               carry_re.unsqueeze(1), carry_im.unsqueeze(1))
        x_re, x_im = cb_re + inj_re, cb_im + inj_im
        return self._project(x_re, x_im, u_c), x_re[:, -1], x_im[:, -1]

    def forward(self, u: torch.Tensor, dt: torch.Tensor, chunk: int = 64,
                checkpoint: bool | None = None) -> torch.Tensor:
        """u: (B, L, H), dt: (B, L) seconds -> (B, L, H).

        The associative scan is log-depth, so autograd would otherwise retain
        log2(chunk) x 4 intermediates per chunk per layer -- about 11 GB for a
        300k-parameter model at L=512, which is why this hung the first time.
        Recomputing the scan in backward trades ~30% compute for ~6x memory.
        """
        B, L, _ = u.shape
        # Checkpointing exists for LONG sequences: at L=512 autograd retains
        # log2(chunk) x 4 scan intermediates per chunk per layer (~11 GB), and
        # recomputing trades ~35% compute for ~6x memory. At L=30 -- every real
        # capture here, since both exporters cap the packet sequence at ~30 --
        # there is no memory problem to solve and the recompute is pure cost.
        # Measured: 8.0s -> 5.2s per 255-flow batch with this off.
        ckpt = (self.training and L > 64) if checkpoint is None else checkpoint
        ys = []
        carry_re = u.new_zeros(B, self.H, self.N)
        carry_im = u.new_zeros(B, self.H, self.N)
        for s in range(0, L, chunk):
            e = min(s + chunk, L)
            args = (u[:, s:e], dt[:, s:e], carry_re, carry_im)
            if ckpt and torch.is_grad_enabled():
                y, carry_re, carry_im = torch.utils.checkpoint.checkpoint(
                    self._chunk, *args, use_reentrant=False)
            else:
                y, carry_re, carry_im = self._chunk(*args)
            ys.append(y)
        return torch.cat(ys, 1)

    # -- recurrent path (streaming inference) ------------------------------
    def init_state(self, batch: int, device=None, dtype=torch.float32):
        z = torch.zeros(batch, self.H, self.N, device=device, dtype=dtype)
        return z, z.clone()

    def step(self, u_t: torch.Tensor, dt_t: torch.Tensor, state):
        """One packet.  u_t: (B, H), dt_t: (B,).  O(1) in sequence length."""
        x_re, x_im = state
        dtc = self._effective_dt(dt_t.unsqueeze(1), u_t.shape[0], 1, u_t.device, u_t.dtype)
        dA_re, dA_im, dB_re, dB_im = self._discretise(dtc)
        dA_re, dA_im = dA_re[:, 0], dA_im[:, 0]
        dB_re, dB_im = dB_re[:, 0], dB_im[:, 0]
        px_re, px_im = _cmul(dA_re, dA_im, x_re, x_im)
        nx_re = px_re + dB_re * u_t.unsqueeze(-1)
        nx_im = px_im + dB_im * u_t.unsqueeze(-1)
        y = self._project(nx_re.unsqueeze(1), nx_im.unsqueeze(1), u_t.unsqueeze(1))[:, 0]
        return y, (nx_re, nx_im)

    # -- interpretability ---------------------------------------------------
    @torch.no_grad()
    def poles(self):
        """Learned time constants (seconds) and natural frequencies (Hz)."""
        tau = 1.0 / torch.exp(self.log_neg_re)
        f = self.im.abs() / (2 * math.pi)
        return tau.flatten().cpu(), f.flatten().cpu()
