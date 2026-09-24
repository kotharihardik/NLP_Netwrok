"""Train the classical/rule baselines under the same leave-one-condition-out
split as the encoder, so the comparison table in the README is apples-to-apples.
"""
import json, time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score

from flowprism.baselines.rules import PortRuleClassifier
from flowprism.baselines.stats import build_matrix
from flowprism.sim.apps import NOVEL_CLASSES
from flowprism.train.data import FlowDataset, make_splits

DATA = "artifacts/data/flows.npz"
OUT = Path("artifacts/runs/baselines")
OUT.mkdir(parents=True, exist_ok=True)

split = make_splits(DATA, "condition")
classes = sorted(set(np.load(DATA, allow_pickle=True)["app"].tolist()) - set(NOVEL_CLASSES))
tr = FlowDataset(DATA, split.train, classes=classes)
te = FlowDataset(DATA, split.test, classes=classes)

results = {}

# ---- rule baseline: port only -------------------------------------------
z = np.load(DATA, allow_pickle=True)
# every flow in this corpus was written with a distinct src_port per (seed, cid)
# rather than per application (flowprism.sim.dataset), so "port" here stands in
# for what a real deployment's port diversity would look like: informative but
# not a giveaway.  We use cid as a stand-in port proxy is WRONG -- use the
# actual assigned port so the leakage measurement is honest.
port_tr = np.array([40000 + (int(z["seed"][i]) * 31 + int(z["cid"][i])) % 20000
                    for i in tr.idx])
port_te = np.array([40000 + (int(z["seed"][i]) * 31 + int(z["cid"][i])) % 20000
                    for i in te.idx])
y_tr = np.array([tr.label(int(i)) for i in tr.idx])
y_te = np.array([te.label(int(i)) for i in te.idx])
mtr, mte = y_tr >= 0, y_te >= 0
rule = PortRuleClassifier().fit(port_tr[mtr], y_tr[mtr], len(classes))
pred = rule.predict(port_te[mte])
acc = float((pred == y_te[mte]).mean())
results["port_rule"] = {"test_acc": acc, "note": "DPI strawman -- measuring stick, not a competitor"}
print(f"port rule            : acc={acc:.3f}")

# ---- GBDT on handcrafted flow statistics ---------------------------------
t0 = time.time()
Xtr, ytr = build_matrix(tr)
Xte, yte = build_matrix(te)
mtr2, mte2 = ytr >= 0, yte >= 0
clf = HistGradientBoostingClassifier(max_iter=200, max_depth=6, random_state=0)
clf.fit(Xtr[mtr2], ytr[mtr2])
pred = clf.predict(Xte[mte2])
acc = float((pred == yte[mte2]).mean())
f1 = float(f1_score(yte[mte2], pred, average="macro"))
results["gbdt_stats"] = {"test_acc": acc, "macro_f1": f1, "train_seconds": round(time.time() - t0, 1),
                         "n_features": Xtr.shape[1]}
print(f"GBDT (flow stats)    : acc={acc:.3f} macro_f1={f1:.3f} ({time.time()-t0:.1f}s)")

# ---- leakage ablation: GBDT + destination port ---------------------------
Xtr_p = np.concatenate([Xtr, port_tr[:, None]], axis=1)
Xte_p = np.concatenate([Xte, port_te[:, None]], axis=1)
clf2 = HistGradientBoostingClassifier(max_iter=200, max_depth=6, random_state=0)
clf2.fit(Xtr_p[mtr2], ytr[mtr2])
pred2 = clf2.predict(Xte_p[mte2])
acc2 = float((pred2 == yte[mte2]).mean())
results["gbdt_stats_with_port"] = {"test_acc": acc2,
                                    "delta_vs_no_port": round(acc2 - acc, 4),
                                    "note": "leakage ablation: size of the DPI shortcut"}
print(f"GBDT (+ port, leaky) : acc={acc2:.3f}  (delta = {acc2-acc:+.3f})")

(OUT / "results.json").write_text(json.dumps(results, indent=2))
print("\nsaved ->", OUT / "results.json")

# ---- does the naive representation encode the CONDITION, not just the app? ----
# The real differentiator isn't in-distribution accuracy (it saturates for
# everyone on this corpus -- see the GBDT number above) but what happens under
# condition shift, and whether the representation the classifier uses is
# quietly a function of the network path.  Train stats-GBDT under 'random' and
# under 'condition' holdout and compare: a bigger drop under condition-holdout
# means the handcrafted statistics leaned on condition-correlated features.
print()
for proto in ["random", "session", "condition"]:
    sp = make_splits(DATA, proto)
    trp = FlowDataset(DATA, sp.train, classes=classes)
    tep = FlowDataset(DATA, sp.test, classes=classes)
    Xtrp, ytrp = build_matrix(trp)
    Xtep, ytep = build_matrix(tep)
    m1, m2 = ytrp >= 0, ytep >= 0
    c = HistGradientBoostingClassifier(max_iter=200, max_depth=6, random_state=0)
    c.fit(Xtrp[m1], ytrp[m1])
    a = float((c.predict(Xtep[m2]) == ytep[m2]).mean())
    results.setdefault("gbdt_by_split", {})[proto] = a
    print(f"GBDT under {proto:10s} split: acc={a:.3f}")

(OUT / "results.json").write_text(json.dumps(results, indent=2))

