"""The streaming server must agree with the batch model.

It buffers the first ctx_window packets, estimates context from them, replays
them, then steps in O(1).  At the last packet of a flow its prediction must
equal what the batch model predicts on the same packets.
"""
import numpy as np
import torch

from flowprism.data.packed import Featurizer
from flowprism.features.extract import N_CONTEXT
from flowprism.models.encoder import EncoderConfig, FlowEncoder
from flowprism.serve.server import StreamingClassifier


def _norm():
    return {"tok_mean": np.zeros(7, np.float32), "tok_std": np.ones(7, np.float32),
            "ctx_mean": np.zeros(N_CONTEXT, np.float32), "ctx_std": np.ones(N_CONTEXT, np.float32),
            "ctx_window": 8}


def test_stream_decision_matches_batch_prediction():
    torch.manual_seed(0)
    model = FlowEncoder(EncoderConfig(n_stats=0, n_classes=5)).eval()
    # make FiLM non-trivial so a context bug would show up
    for lin in model.film:
        torch.nn.init.normal_(lin.weight, std=0.1)
    feat = Featurizer(_norm(), "cpu")
    clf = StreamingClassifier(model, feat, list("abcde"), threshold=1.1)  # never early-exit
    rng = np.random.default_rng(0)
    for L in (3, 8, 20):
        dt = np.r_[0.0, rng.exponential(0.02, L - 1)].astype(np.float32)
        d = rng.choice([-1.0, 1.0], L).astype(np.float32)
        s = rng.integers(40, 1500, L).astype(np.float32)
        clf.open_flow("f")
        for i in range(L):
            fs = clf.push_packet("f", float(dt[i]), float(d[i]), float(s[i]))
        x = feat(torch.from_numpy(dt)[None], torch.from_numpy(d)[None], torch.from_numpy(s)[None],
                 torch.tensor([L]))
        _, _, logits = model(x["tokens"], x["dt"], x["lengths"], x["ctx"], x["mask"])
        probs = torch.softmax(logits, -1)[0]
        assert fs.pred == int(probs.argmax()), L
        assert abs(fs.prob - float(probs.max())) < 1e-4, L
        clf.close_flow("f")
