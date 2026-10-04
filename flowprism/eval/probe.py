"""The domain probe: what does the frozen embedding still know about the capture?

The invariance claim ("the embedding encodes the application, not the path it
was observed on") is not asserted anywhere in this project -- it is measured
here.  Freeze the encoder, train a linear classifier on its embeddings to
predict a nuisance factor, and compare against the majority-class baseline:

  above_chance ~ 0   the factor is not linearly recoverable: conditioned out
  above_chance >> 0  the embedding still encodes it

Factors on real traffic: capture hour (both corpora), capture device (MIRAGE:
a different radio, TCP stack and clock).  Two controls make the numbers
interpretable:
  class_control  the probe predicting the class itself.  If THIS were near
                 baseline, a low nuisance score would mean "empty embedding",
                 not "invariant embedding".
  asn (CESNET)   destination network.  Not a nuisance at all -- AS15169 *is*
                 Google -- so a high score shows the probe can find real
                 structure when it is there.

Cross-validated (stratified k-fold) so a probe never scores the flows it was
fit on.  Linear on purpose: a linear probe answers "is it readily available
to a downstream classifier?", which is the operational question.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


def probe_accuracy(z: np.ndarray, factor: np.ndarray, n_splits: int = 4, seed: int = 0) -> dict:
    factor = np.asarray(factor)
    classes, counts = np.unique(factor, return_counts=True)
    keep = np.isin(factor, classes[counts >= n_splits])       # folds need >= 1 per class
    z, factor = z[keep], factor[keep]
    classes, counts = np.unique(factor, return_counts=True)
    chance = float(counts.max() / counts.sum())
    if classes.size < 2:
        return {"accuracy": chance, "chance": chance, "n": int(factor.size), "above_chance": 0.0}
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    correct = 0
    for tr, te in skf.split(z, factor):
        clf = LogisticRegression(max_iter=500, C=1.0)
        clf.fit(z[tr], factor[tr])
        correct += int((clf.predict(z[te]) == factor[te]).sum())
    acc = correct / factor.size
    return {"accuracy": float(acc), "chance": chance, "n": int(factor.size),
            "above_chance": float(acc - chance)}
