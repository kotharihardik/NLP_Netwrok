"""Gradient-boosted trees on hand-built features -- the baseline to beat.

The first question an interviewer asks about a neural traffic classifier is
"why not XGBoost on flow statistics?"  This answers it on identical splits:

  stats       the flow-level features the neural model's stats stream gets
              (CESNET: packet-size / inter-arrival histograms + totals;
              MIRAGE: 21 statistics computed from the observed packets)
  stats+seq   the same plus the raw first-30-packet sequence flattened
              (gap ms, signed size) -- what the neural sequence path sees

Also measures how much the split protocol matters (random vs temporal vs
purged with 0 / 15 / 60 min embargo) -- the cheap way to see leakage, since
a GBDT trains in minutes.  CESNET training sets are subsampled (stated in the
output) because sklearn's HistGradientBoosting on 1.1M x 132 features for 17
classes would take hours on a laptop CPU.

    nice python scripts/baselines.py --dataset cesnet
    nice python scripts/baselines.py --dataset mirage
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import build_split  # noqa: E402

from flowprism.baselines.stats import flow_statistics  # noqa: E402
from flowprism.data.packed import PackedFlows  # noqa: E402
from flowprism.eval.metrics import accuracy, macro_f1  # noqa: E402

CFG = {
    "cesnet": dict(data="artifacts/real/flows_cesnet_2day.npz", max_len=30,
                   runs=[("stats", "purged", 15), ("stats+seq", "purged", 15),
                         ("stats", "random", 0), ("stats", "temporal", 0),
                         ("stats", "purged", 60)]),
    "mirage": dict(data="artifacts/real/flows_mirage.npz", max_len=32,
                   runs=[("stats", "device", 0), ("stats+seq", "device", 0),
                         ("stats", "random", 0), ("stats+seq", "random", 0)]),
}


def features(data: PackedFlows, idx, kind):
    if data.stats is not None:
        st = data.stats[idx]
    else:
        st = np.stack([flow_statistics(data.dt[i, :data.lengths[i]], data.direction[i, :data.lengths[i]],
                                       data.size[i, :data.lengths[i]]) for i in idx])
    if kind == "stats":
        return st
    v = np.arange(data.max_len)[None, :] < data.lengths[idx, None]
    seq = np.concatenate([np.log1p(data.dt[idx] * 1e3) * v,
                          data.size[idx] * data.direction[idx] / 1500.0], axis=1)
    return np.concatenate([st, seq], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(CFG))
    ap.add_argument("--max-train", type=int, default=300_000)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    c = CFG[a.dataset]
    data = PackedFlows(c["data"], max_len=c["max_len"])
    rng = np.random.default_rng(0)
    results = []
    for kind, split_name, gap in c["runs"]:
        sp = build_split(data, split_name, gap, 0)
        tr = sp.train if sp.train.size <= a.max_train else np.sort(rng.choice(sp.train, a.max_train, replace=False))
        t0 = time.time()
        Xtr, Xte = features(data, tr, kind), features(data, sp.test, kind)
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                             early_stopping=True, validation_fraction=0.1,
                                             random_state=0)
        clf.fit(Xtr, data.y[tr])
        pred = clf.predict(Xte)
        r = {"features": kind, "split": sp.summary(), "n_train_used": int(tr.size),
             "n_features": int(Xtr.shape[1]), "acc": accuracy(data.y[sp.test], pred),
             "macro_f1": macro_f1(data.y[sp.test], pred), "iters": int(clf.n_iter_),
             "seconds": round(time.time() - t0, 1)}
        results.append(r)
        print(f"  GBDT {kind:9s} {split_name:8s} gap={gap:>3}m  acc={r['acc']:.4f} "
              f"F1={r['macro_f1']:.4f}  (train {tr.size:,}, {r['seconds']:.0f}s)", flush=True)
    out = Path(a.out or f"artifacts/runs/{a.dataset}/gbdt.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"wrote {out}")


# ---------------------------------------------------------------- the ladder
# Every rung is the obvious "why not just use X?" question, on the SAME features
# (flow statistics + flattened packet sequence) and the SAME split as the
# neural model, then compared with it flow-by-flow (paired bootstrap, McNemar).
# best neural model per corpus, selected on VALIDATION accuracy (LSTM mixer on both)
LADDER = {"cesnet": dict(split="purged", gap=15, best_run="artifacts/runs/cesnet/lstm"),
          "mirage": dict(split="device", gap=0, best_run="artifacts/runs/mirage/lstm")}


def ladder_models(seed=0):
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return [
        ("majority class", DummyClassifier(strategy="most_frequent")),
        ("logistic regression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=1.0))),
        ("random forest (300 trees)", RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                             n_jobs=-1, random_state=seed)),
        # Tuned, not default: lr 0.1 without early stopping DIVERGED on CESNET
        # (43% after 300 rounds), and lr 0.1 with early stopping plateaued at
        # ~79%. Lower rate + L2 + bigger trees + patience is the tuned setting.
        ("GBDT (tuned)", HistGradientBoostingClassifier(max_iter=1500, learning_rate=0.05,
                                                        max_leaf_nodes=127, l2_regularization=1.0,
                                                        early_stopping=True, n_iter_no_change=40,
                                                        validation_fraction=0.1, random_state=seed)),
    ]


def ladder(dataset: str, max_train: int):
    import torch
    from flowprism.eval.metrics import log_prior, prior_correction
    from flowprism.eval.significance import bootstrap_ci, mcnemar, paired_bootstrap
    c, L = CFG[dataset], LADDER[dataset]
    data = PackedFlows(c["data"], max_len=c["max_len"])
    sp = build_split(data, L["split"], L["gap"], 0)
    rng = np.random.default_rng(0)
    tr = sp.train if sp.train.size <= max_train else np.sort(rng.choice(sp.train, max_train, replace=False))
    Xtr, Xte = features(data, tr, "stats+seq"), features(data, sp.test, "stats+seq")
    yte = data.y[sp.test]

    # the neural model's predictions on the same flows, Bayes decision rule
    run = Path(L["best_run"])
    p = np.load(run / "test_preds.npz")
    assert np.array_equal(p["idx"], sp.test), "neural run used a different test split"
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    ours = prior_correction(p["logits"].astype(np.float32), log_prior(ck["train_counts"]), 1.0).argmax(1)

    rows = [{"model": "FlowPrism (this project)", "acc": bootstrap_ci(yte, ours),
             "macro_f1": macro_f1(yte, ours), "train_flows": int(sp.train.size)}]
    print(f"  {'FlowPrism':28s} acc={rows[0]['acc']['value']:.4f}  F1={rows[0]['macro_f1']:.4f}", flush=True)
    for name, clf in ladder_models():
        t0 = time.time()
        clf.fit(Xtr, data.y[tr])
        pred = clf.predict(Xte)
        r = {"model": name, "acc": bootstrap_ci(yte, pred), "macro_f1": macro_f1(yte, pred),
             "train_flows": int(tr.size), "seconds": round(time.time() - t0, 1),
             "flowprism_minus_this": paired_bootstrap(yte, ours, pred),
             "mcnemar": mcnemar(yte, ours, pred)}
        if hasattr(clf, "n_iter_"):
            r["iters"] = int(clf.n_iter_)
        rows.append(r)
        d = r["flowprism_minus_this"]
        print(f"  {name:28s} acc={r['acc']['value']:.4f}  F1={r['macro_f1']:.4f}  "
              f"FlowPrism {d['diff']*100:+.2f} [{d['lo']*100:+.2f},{d['hi']*100:+.2f}]  "
              f"({r['seconds']:.0f}s)", flush=True)
    out = Path(f"artifacts/runs/{dataset}/baseline_ladder.json")
    out.write_text(json.dumps({"split": sp.summary(), "features": int(Xtr.shape[1]), "rows": rows},
                              indent=2))
    print(f"wrote {out}")


def xgboost_rung(dataset: str, max_train: int):
    """Add an XGBoost row to an existing ladder (same features, split and paired test).

    Early stopping uses the real VALIDATION split, not a random slice of train,
    so the stopping point respects the temporal / cross-device protocol.
    """
    import torch
    import xgboost as xgb
    from flowprism.eval.metrics import log_prior, prior_correction
    from flowprism.eval.significance import bootstrap_ci, mcnemar, paired_bootstrap
    c, L = CFG[dataset], LADDER[dataset]
    data = PackedFlows(c["data"], max_len=c["max_len"])
    sp = build_split(data, L["split"], L["gap"], 0)
    rng = np.random.default_rng(0)
    tr = sp.train if sp.train.size <= max_train else np.sort(rng.choice(sp.train, max_train, replace=False))
    va = sp.val if sp.val.size <= 50_000 else np.sort(rng.choice(sp.val, 50_000, replace=False))
    Xtr, Xva, Xte = (features(data, i, "stats+seq") for i in (tr, va, sp.test))
    yte = data.y[sp.test]
    run = Path(L["best_run"])
    p = np.load(run / "test_preds.npz")
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    ours = prior_correction(p["logits"].astype(np.float32), log_prior(ck["train_counts"]), 1.0).argmax(1)
    t0 = time.time()
    clf = xgb.XGBClassifier(n_estimators=3000, learning_rate=0.05, max_depth=8, subsample=0.8,
                            colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist",
                            early_stopping_rounds=50, eval_metric="mlogloss", n_jobs=-1,
                            random_state=0)
    clf.fit(Xtr, data.y[tr], eval_set=[(Xva, data.y[va])], verbose=False)
    pred = clf.predict(Xte)
    label = "XGBoost (tuned)" + ("" if tr.size == sp.train.size else f", {tr.size // 1000}k train flows")
    row = {"model": label, "acc": bootstrap_ci(yte, pred), "macro_f1": macro_f1(yte, pred),
           "train_flows": int(tr.size), "seconds": round(time.time() - t0, 1),
           "iters": int(clf.best_iteration) + 1,
           "flowprism_minus_this": paired_bootstrap(yte, ours, pred), "mcnemar": mcnemar(yte, ours, pred)}
    row["vs_run"] = str(run)
    np.savez_compressed(Path(f"artifacts/runs/{dataset}/xgboost_test_preds.npz"),
                        idx=sp.test, pred=pred.astype(np.int16))
    d = row["flowprism_minus_this"]
    print(f"  XGBoost (tuned)  acc={row['acc']['value']:.4f}  F1={row['macro_f1']:.4f}  "
          f"rounds={row['iters']}  FlowPrism {d['diff']*100:+.2f} [{d['lo']*100:+.2f},{d['hi']*100:+.2f}]  "
          f"({row['seconds']:.0f}s)", flush=True)
    path = Path(f"artifacts/runs/{dataset}/baseline_ladder.json")
    j = json.loads(path.read_text())
    j["rows"] = [r for r in j["rows"] if r["model"] != row["model"]] + [row]
    j["xgboost_compared_against"] = str(run)
    path.write_text(json.dumps(j, indent=2))
    print(f"updated {path}")


if __name__ == "__main__":
    if "--xgboost" in sys.argv:
        ds = sys.argv[sys.argv.index("--xgboost") + 1]
        mt = int(sys.argv[sys.argv.index("--max-train") + 1]) if "--max-train" in sys.argv else 300_000
        xgboost_rung(ds, mt)
    elif "--ladder" in sys.argv:
        ds = sys.argv[sys.argv.index("--ladder") + 1]
        mt = int(sys.argv[sys.argv.index("--max-train") + 1]) if "--max-train" in sys.argv else 600_000
        ladder(ds, mt)
    else:
        main()
