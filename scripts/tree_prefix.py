"""Early decision: can a tree trained the SAME way decide from the first k packets?

FlowPrism's streaming model is trained with channel + prefix augmentation and
evaluated on the first 2/4/8/16/32 packets.  The fair tree comparison gets the
identical treatment: training set = clean + 2 channel-augmented copies, each
copy truncated to a random prefix k in {4, 8, 16, full} half the time (the
same rule as `train/loop.py`), features recomputed from what is left.
"""
import json, sys
from pathlib import Path
import numpy as np, torch
from sklearn.ensemble import RandomForestClassifier
sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import features  # noqa: E402
from train import build_split  # noqa: E402
from tree_robustness import _View  # noqa: E402
from flowprism.data.packed import PackedFlows  # noqa: E402
from flowprism.eval.metrics import accuracy  # noqa: E402
from flowprism.train import augment as A  # noqa: E402


def view(data, idx, tf):
    b = data.fetch(idx, "cpu")
    dt, d, s, ln = tf(b["dt"], b["direction"], b["size"], b["lengths"])
    return _View(dt.numpy(), d.numpy().astype(np.int8), s.numpy().astype(np.int16), ln.numpy(), data.max_len)


def train_tf(dt, d, s, ln):
    dt, d, s, ln = A.augment(dt, d, s, ln, strength=1.0)
    ks = torch.tensor([4, 8, 16])[torch.randint(3, ln.shape)]
    k = torch.where(torch.rand(ln.shape) < 0.5, ks, torch.full_like(ks, 32))
    return A.prefix(dt, d, s, ln, k)


def main():
    torch.manual_seed(0)
    data = PackedFlows("artifacts/real/flows_mirage.npz", max_len=32)
    sp = build_split(data, "device", 0, 0)
    test = np.sort(np.random.default_rng(0).choice(sp.test, 40_000, replace=False))
    tr = sp.train
    X = [features(data, tr, "stats+seq")] + [features(view(data, tr, train_tf), np.arange(tr.size), "stats+seq")
                                            for _ in range(2)]
    clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=0)
    clf.fit(np.concatenate(X), np.tile(data.y[tr], 3))
    out = {}
    for k in (2, 4, 8, 16, 32):
        v = view(data, test, lambda dt, d, s, ln, k=k: A.prefix(dt, d, s, ln, torch.full_like(ln, k)))
        out[str(k)] = accuracy(data.y[test], clf.predict(features(v, np.arange(test.size), "stats+seq")))
    print("random forest + aug + prefix:", " ".join(f"{k}:{x:.3f}" for k, x in out.items()))
    Path("artifacts/runs/mirage/tree_prefix.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
