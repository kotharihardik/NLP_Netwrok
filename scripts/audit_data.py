"""Audit a corpus before trusting any number trained on it.

    python scripts/audit_data.py --dataset cesnet [--run artifacts/runs/cesnet/main]

Four questions, each of which has changed a conclusion in this project:

1. Shape of the data -- class balance, sequence lengths, and how quantised
   the clock is (CESNET's exporter timestamps in whole milliseconds, so about
   half of all gaps are exactly zero; MIRAGE's are microseconds).
2. Exact-duplicate leakage.  How many test flows have a packet sequence
   (direction x size, first 30 packets) that ALSO occurs in training?  Short
   QUIC flows are highly repetitive, so a model can score on those by lookup.
   Measured per split protocol: random vs temporal vs purged.
3. Label ambiguity.  How many test flows share their exact sequence with a
   training flow of a DIFFERENT class?  For those the packet sequence alone
   cannot determine the class -- a floor on error for any model that sees
   only the sequence.
4. (with --run) Model accuracy on duplicated vs never-seen sequences -- how
   much of the headline is lookup.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import build_split  # noqa: E402

from flowprism.data.packed import PackedFlows  # noqa: E402

CFG = {"cesnet": ("artifacts/real/flows_cesnet_2day.npz", 30, ["random", "temporal", "purged"]),
       "mirage": ("artifacts/real/flows_mirage.npz", 32, ["random", "device"])}


def sequence_keys(data: PackedFlows) -> np.ndarray:
    signed = (data.size.astype(np.int32) * data.direction.astype(np.int32)).astype(np.int16)
    signed = np.ascontiguousarray(signed)
    return np.array([hash(signed[i, :data.lengths[i]].tobytes()) for i in range(len(data))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(CFG))
    ap.add_argument("--run", default="")
    a = ap.parse_args()
    path, max_len, protocols = CFG[a.dataset]
    data = PackedFlows(path, max_len=max_len, use_stats=False)
    n = len(data)
    counts = np.bincount(data.y, minlength=len(data.classes))
    v = np.arange(data.max_len)[None, :] < data.lengths[:, None]
    rep = {"n_flows": int(n), "n_classes": len(data.classes),
           "class_share": {c: float(k / n) for c, k in zip(data.classes, counts)},
           "imbalance_ratio": float(counts.max() / max(counts.min(), 1)),
           "length_percentiles": np.percentile(data.lengths, [5, 25, 50, 75, 95]).tolist(),
           # dt[0] is 0 by definition (no predecessor) -- count real gaps only
           "zero_gap_fraction": float((data.dt[:, 1:][v[:, 1:]] == 0).mean()),
           "splits": {}}
    print(f"{a.dataset}: {n:,} flows, {len(data.classes)} classes, imbalance "
          f"{rep['imbalance_ratio']:.0f}:1, {rep['zero_gap_fraction']*100:.1f}% zero gaps, "
          f"median length {rep['length_percentiles'][2]:.0f}")

    keys = sequence_keys(data)
    for proto in protocols:
        sp = build_split(data, proto, 15.0, 0)
        labels_of = defaultdict(set)
        for k, y in zip(keys[sp.train], data.y[sp.train]):
            labels_of[k].add(int(y))
        te_k, te_y = keys[sp.test], data.y[sp.test]
        dup = np.array([k in labels_of for k in te_k])
        conflict = np.array([k in labels_of and (len(labels_of[k]) > 1 or y not in labels_of[k])
                             for k, y in zip(te_k, te_y)])
        r = {"split": sp.summary(), "test_dup_frac": float(dup.mean()),
             "test_conflicting_label_frac": float(conflict.mean())}
        rep["splits"][proto] = r
        print(f"  {proto:8s}: {dup.mean()*100:5.1f}% of test sequences also occur in train; "
              f"{conflict.mean()*100:5.1f}% occur there with a different label")
        if a.run and proto == json.loads(Path(a.run, "summary.json").read_text())["args"]["split"]:
            p = np.load(Path(a.run) / "test_preds.npz")
            assert np.array_equal(p["idx"], sp.test)
            correct = p["logits"].astype(np.float32).argmax(1) == p["y"]
            r["model_acc_on_duplicates"] = float(correct[dup].mean())
            r["model_acc_on_novel"] = float(correct[~dup].mean())
            print(f"            model accuracy: {correct[dup].mean()*100:.1f}% on duplicated, "
                  f"{correct[~dup].mean()*100:.1f}% on never-seen sequences")
    out = Path(f"artifacts/runs/{a.dataset}/audit.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
