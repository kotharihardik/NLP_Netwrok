"""Train the primary FiLM + measured-dt model on the leave-one-condition-out split."""
import argparse, json, time
from pathlib import Path
import torch
from flowprism.models.encoder import EncoderConfig
from flowprism.sim.apps import KNOWN_CLASSES
from flowprism.train.data import make_splits
from flowprism.train.loop import train, embed_all, pick_device
from flowprism.train.loop import proto_accuracy

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="artifacts/data/flows.npz")
ap.add_argument("--out", default="artifacts/runs/main")
ap.add_argument("--protocol", default="condition")
ap.add_argument("--context-mode", default="film")
ap.add_argument("--use-measured-dt", type=int, default=1)
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--batches", type=int, default=90)
ap.add_argument("--max-len", type=int, default=256)
ap.add_argument("--vrex", type=float, default=0.0)
ap.add_argument("--device", default="auto")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--balanced-sampler", type=int, default=1)
a = ap.parse_args()

split = make_splits(a.data, a.protocol, seed=a.seed)
print(f"[{a.out}] split={split.name} train={split.train.size} val={split.val.size} "
      f"test={split.test.size}  {split.note}")

cfg = EncoderConfig(context_mode=a.context_mode, use_measured_dt=bool(a.use_measured_dt),
                    n_classes=len(KNOWN_CLASSES))

t0 = time.time()
model, norm, history, best = train(
    a.data, split, cfg, a.out, epochs=a.epochs, batches_per_epoch=a.batches,
    max_len=a.max_len, vrex_weight=a.vrex, device=a.device, seed=a.seed,
    balanced_sampler=bool(a.balanced_sampler),
)
elapsed = time.time() - t0
print(f"[{a.out}] done in {elapsed:.0f}s  best val proto-acc={best:.3f}")

# test-set number, from the checkpoint that had the best val score
dev = pick_device(a.device)
ck = torch.load(Path(a.out) / "best.pt", map_location=dev, weights_only=False)
model.load_state_dict(ck["model"])
model.to(dev).eval()

from flowprism.train.data import FlowDataset
test_ds = FlowDataset(a.data, split.test, max_len=a.max_len, normaliser=norm, classes=ck["classes"])
zt, yt, ct, it = embed_all(model, test_ds, dev)
protos = ck["protos"].to(zt.device)
test_acc = proto_accuracy(zt, yt, protos)
print(f"[{a.out}] TEST proto-acc ({split.name} split) = {test_acc:.4f}")

summary = {"out": a.out, "split": split.name, "context_mode": a.context_mode,
           "use_measured_dt": bool(a.use_measured_dt), "vrex": a.vrex,
           "balanced_sampler": bool(a.balanced_sampler),
           "epochs": a.epochs, "batches": a.batches, "max_len": a.max_len,
           "seed": a.seed, "elapsed_s": round(elapsed, 1),
           "best_val_acc": best, "test_acc": test_acc,
           "n_params": model.n_params(), "state_bytes_per_flow": model.state_bytes()}
(Path(a.out) / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
