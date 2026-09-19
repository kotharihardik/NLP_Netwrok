"""Objectives.

Supervised contrastive is the base -- labels exist, so SupCon dominates SimCLR,
and unlike triplet it needs no hard-negative mining to be stable.  The auxiliary
cross-entropy term is kept for two concrete reasons rather than out of habit: it
stabilises the first few hundred steps when the embedding space is still
isotropic, and it yields logits that can be temperature-calibrated for the
confidence gate the control loop needs.

VREx is available but off by default.  It penalises the *variance of risk across
environments* (here, across network conditions), and it is the ablation that
answers "does an explicit invariance penalty add anything once the sampler
already draws positives across conditions?".  It is preferred over IRM (whose penalty is notoriously hard to tune).

NOTE, and worth being able to defend: this file originally also rejected
gradient reversal, on the a-priori argument that an adversarial term "fights
the contrastive objective". That reasoning was never measured. The domain
probe later found +5.9 points of residual device information surviving in the
embedding -- i.e. the sampler and FiLM together were NOT sufficient, which is
exactly the gap an adversarial term exists to close. Gradient reversal is now
implemented (`flowprism.models.encoder.GradientReversal`) and switchable, and
the original objection survives as a real risk to watch rather than a reason
not to try: if the nuisance factor correlates with the label (destination ASN
on CESNET is nearly a synonym for the service), the adversary will destroy
signal, and the ablation has to show that it does not.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def supcon_loss(z: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1):
    """Khosla et al. 2020, L_out form.  z must be L2-normalised."""
    B = z.shape[0]
    sim = (z @ z.T) / temperature
    eye = torch.eye(B, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (labels[:, None] == labels[None, :]) & ~eye
    n_pos = pos.sum(1)
    valid = n_pos > 0
    if not valid.any():
        return z.sum() * 0.0
    loss = -(log_prob * pos).sum(1)[valid] / n_pos[valid]
    return loss.mean()


def vrex_penalty(losses_per_env: list[torch.Tensor]) -> torch.Tensor:
    """Variance across per-environment risks (Krueger et al. 2021)."""
    if len(losses_per_env) < 2:
        return torch.zeros((), device=losses_per_env[0].device)
    r = torch.stack([l.mean() for l in losses_per_env])
    return r.var(unbiased=False)


def alignment_uniformity(z: torch.Tensor, labels: torch.Tensor, t: float = 2.0):
    """Wang & Isola 2020 -- what the cosine-similarity KPI should have been.

    Alignment: mean squared distance between same-class pairs (lower is better).
    Uniformity: log of the mean Gaussian potential (lower = better spread).
    A collapsed encoder scores perfectly on the KPI and terribly on uniformity,
    which is exactly why both are reported.
    """
    with torch.no_grad():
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
    d = z.shape[1]
    protos = torch.zeros(n_classes, d, device=z.device)
    for c in range(n_classes):
        m = labels == c
        if m.any():
            protos[c] = z[m].mean(0)
    return F.normalize(protos, dim=-1)


# --------------------------------------------------------------- imbalance

def class_balanced_weights(counts, beta: float = 0.999, device=None):
    """Cui et al. 2019, "effective number of samples": w_c = (1-beta)/(1-beta^n_c).

    Why not plain inverse frequency: with a 28%-vs-0.2% imbalance, 1/n gives the
    rarest class a weight ~140x the largest, which makes the gradient hostage to
    a handful of possibly-mislabelled flows. The effective-number formulation
    saturates -- additional samples of an already-common class add almost no new
    information, so the weight flattens rather than scaling without bound. beta
    interpolates between no weighting (0) and inverse frequency (->1).

    Motivated by measurement, not principle: macro-F1 was 79.1 against 84.6
    accuracy, i.e. the model was buying overall accuracy with the rare classes.
    """
    n = torch.as_tensor(counts, dtype=torch.float32, device=device).clamp(min=1)
    eff = (1.0 - torch.pow(beta, n)) / (1.0 - beta)
    w = 1.0 / eff
    return w / w.mean()          # mean-1 so the loss scale is unchanged


class MomentumQueue:
    """MoCo-style FIFO of past embeddings, to enlarge the SupCon negative set.

    Measured motivation: at batch 40 each anchor saw 35 negatives and the model
    reached 42.8%; at batch 255 (219 negatives) it reached 80.3%. Negatives
    clearly matter here, and the obvious fix -- a bigger batch -- costs memory
    and compute quadratically in this setting. A queue decouples the two: keep
    the batch at 255, but compare against the last K embeddings as well.

    The embeddings are produced by a momentum ("slow") copy of the encoder
    rather than the live one, because queued vectors were computed by older
    weights; a momentum encoder keeps the queue approximately self-consistent
    instead of mixing arbitrarily stale representations.

    Counter-arguments an interviewer should get a real answer to:
      * Staleness -- entries at the back of the queue are up to K/batch steps
        old. Mitigated by the momentum encoder, not eliminated. Shrink K if the
        representation is still moving fast (early training).
      * Label-awareness -- this is SUPERVISED contrastive, so a queued entry of
        the same class is a POSITIVE, not a negative. The mask below handles
        that; treating the queue as all-negatives (the MoCo default, which is
        unsupervised) would actively push apart flows of the same application.
    """

    def __init__(self, dim: int, size: int = 8192, device=None):
        self.size = size
        self.z = torch.zeros(size, dim, device=device)
        self.y = torch.full((size,), -1, dtype=torch.long, device=device)
        self.ptr = 0
        self.filled = 0

    @torch.no_grad()
    def push(self, z: torch.Tensor, y: torch.Tensor):
        b = z.shape[0]
        idx = (torch.arange(b, device=z.device) + self.ptr) % self.size
        self.z[idx] = z.detach()
        self.y[idx] = y.detach()
        self.ptr = int((self.ptr + b) % self.size)
        self.filled = min(self.filled + b, self.size)

    def get(self):
        if self.filled == 0:
            return None, None
        return self.z[: self.filled], self.y[: self.filled]


def supcon_loss_with_queue(z, labels, queue: "MomentumQueue | None" = None,
                           temperature: float = 0.1):
    """SupCon where the denominator also ranges over a queue of past embeddings.

    Falls back to the plain in-batch loss when the queue is empty, so the first
    steps of training behave exactly as before.
    """
    if queue is None:
        return supcon_loss(z, labels, temperature)
    qz, qy = queue.get()
    if qz is None:
        return supcon_loss(z, labels, temperature)

    B = z.shape[0]
    sim_in = (z @ z.T) / temperature
    sim_q = (z @ qz.T) / temperature
    sim = torch.cat([sim_in, sim_q], dim=1)

    eye = torch.zeros_like(sim, dtype=torch.bool)
    eye[:, :B] = torch.eye(B, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)                       # never self-compare

    all_y = torch.cat([labels, qy], dim=0)
    pos = (labels[:, None] == all_y[None, :]) & ~eye       # queue positives count
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    n_pos = pos.sum(1)
    keep = n_pos > 0
    if not keep.any():
        return z.sum() * 0.0
    loss = -(log_prob * pos).sum(1)[keep] / n_pos[keep]
    return loss.mean()
