"""Batched inference with an optional intervention on the raw packets.

Every evaluation in this project is "run the model on these flows, possibly
after doing something to their packets first":

  plain accuracy          nothing
  early exit              keep only the first k packets
  robustness curves       add jitter / loss / rate change of a known severity
  counterfactual tests    destroy timing, sizes or order and see what breaks

so there is one function, `predict`, with a `transform(dt, direction, size,
lengths) -> same` hook applied BEFORE featurisation.  Context is recomputed
from the transformed packets (features are computed on-device from whatever
the model is shown), which is what makes a perturbation test honest: the
FiLM path sees the perturbed path, not the original one.

Batches are a fixed size and the last one is padded by repetition, so a
compiled model never sees a new shape and never recompiles.
"""

from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def predict(model, data, idx, featurizer, device, batch: int = 512, transform=None,
            with_embeddings: bool = True):
    """-> dict(logits (n,C), z (n,d) or None, y (n,), lengths (n,)) as NumPy."""
    was_training = model.training
    model.eval()
    idx = np.asarray(idx)
    out_l, out_z, out_len = [], [], []
    for a in range(0, idx.size, batch):
        chunk = idx[a:a + batch]
        n_real = chunk.size
        if n_real < batch:
            chunk = np.concatenate([chunk, np.resize(chunk, batch - n_real)])
        b = data.fetch(chunk, device)
        dt, d, s, ln = b["dt"], b["direction"], b["size"], b["lengths"]
        if transform is not None:
            dt, d, s, ln = transform(dt, d, s, ln)
        x = featurizer(dt, d, s, ln, b.get("stats"))
        z, _, logits = model(x["tokens"], x["dt"], x["lengths"], x["ctx"], x["mask"], x["stats"])
        out_l.append(logits[:n_real].float().cpu())
        out_len.append(ln[:n_real].cpu())
        if with_embeddings:
            out_z.append(z[:n_real].float().cpu())
    if was_training:
        model.train()
    return {"logits": torch.cat(out_l).numpy(),
            "z": torch.cat(out_z).numpy() if with_embeddings else None,
            "y": data.y[idx], "lengths": torch.cat(out_len).numpy()}
