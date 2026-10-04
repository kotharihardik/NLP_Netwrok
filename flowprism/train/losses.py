"""Objectives.

Supervised contrastive (SupCon, Khosla et al. 2020) is the base.  Labels
exist, so SupCon dominates SimCLR, and unlike triplet loss it needs no
hard-negative mining to be stable -- every other flow in the batch is used.
Combined with the class x condition batch sampler, its positives are "same
application under a different condition", which is the invariance wanted.

A cross-entropy term on a linear head is kept alongside it for two concrete
reasons rather than habit: it stabilises the first few hundred steps while the
embedding is still near-isotropic, and it yields logits -- which is what
temperature scaling, conformal prediction and prior correction all need.
(Nearest-prototype and k-NN scoring are still reported, on the embedding.)

Removed after measurement (see docs/adr/0008): a MoCo-style negative queue,
class-balanced reweighting and VREx.  None beat the plain objective.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def supcon_loss(z: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1):
    """L_out form.  z must be L2-normalised."""
    B = z.shape[0]
    sim = (z @ z.T) / temperature
    eye = torch.eye(B, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (labels[:, None] == labels[None, :]) & ~eye
    n_pos = pos.sum(1)
    valid = n_pos > 0
    loss = -(log_prob * pos).sum(1) / n_pos.clamp(min=1)
    return (loss * valid).sum() / valid.sum().clamp(min=1)


@torch.no_grad()
def alignment_uniformity(z: torch.Tensor, labels: torch.Tensor, t: float = 2.0):
    """Wang & Isola 2020.  Alignment: mean squared distance between same-class
    pairs (lower = tighter classes).  Uniformity: log mean Gaussian potential
    over all pairs (lower = better spread).  A collapsed encoder scores well on
    "intra-class cosine" and terribly on uniformity -- which is why both are
    tracked instead of a single similarity KPI."""
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(z.shape[0], dtype=torch.bool, device=z.device)
    d2 = torch.cdist(z, z).pow(2)
    pos = same & ~eye
    align = d2[pos].mean() if pos.any() else torch.tensor(float("nan"))
    unif = torch.log(torch.exp(-t * d2[~eye]).mean())
    return float(align), float(unif)


@torch.no_grad()
def class_prototypes(z: torch.Tensor, labels: torch.Tensor, n_classes: int):
    """Normalised class means.  Enrolling a new class is a row append, not a retrain."""
    protos = torch.zeros(n_classes, z.shape[1], device=z.device)
    protos.index_add_(0, labels, z)
    return F.normalize(protos, dim=-1)
