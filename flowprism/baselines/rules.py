"""The DPI strawman: classify by destination port alone.

Not a competitor -- a measuring stick.  Its accuracy is the ceiling of what
static rule-based classification can do on this corpus, and the corpus assigns
every application the same port distribution (see flowprism.sim.pcapio), so
this baseline's honest ceiling is close to chance.  What it is actually for is
the port-leakage ablation: retrain the GBDT baseline WITH port as a feature and
compare against this number and against the port-free GBDT, which brackets
exactly how much a real deployment's port diversity would be worth.
"""
from __future__ import annotations
import numpy as np
from collections import Counter


class PortRuleClassifier:
    def fit(self, ports: np.ndarray, y: np.ndarray, n_classes: int):
        self.table = {}
        for p, c in zip(ports.tolist(), y.tolist()):
            self.table.setdefault(p, Counter())[c] += 1
        self.majority = Counter(y.tolist()).most_common(1)[0][0]
        return self

    def predict(self, ports: np.ndarray) -> np.ndarray:
        out = []
        for p in ports.tolist():
            c = self.table.get(p)
            out.append(c.most_common(1)[0][0] if c else self.majority)
        return np.asarray(out)
