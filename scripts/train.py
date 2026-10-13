"""Train one model on a real corpus and dump its test-set predictions.

    python scripts/train.py --data artifacts/real/flows_cesnet_2day.npz \
        --split purged --out artifacts/runs/cesnet_main
    python scripts/train.py --data artifacts/real/flows_mirage.npz \
        --split device --prefix-ks 4,8,16 --out artifacts/runs/mirage_main

Every model/training switch that `scripts/ablate.py` toggles is a flag here,
so an ablation arm is exactly "the main command plus one flag".  Test logits
are saved (float16) so arms can be compared flow-by-flow with paired tests
without re-running inference.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from flowprism.data.packed import PackedFlows
from flowprism.data.splits import device_split, hold_out_classes, random_split, temporal_split
from flowprism.eval.inference import predict
from flowprism.eval.metrics import accuracy, macro_f1
from flowprism.models.encoder import EncoderConfig
from flowprism.train.loop import TrainConfig, load_run, pick_device, train


def build_split(data: PackedFlows, name: str, gap_min: float, seed: int):
    m = data.meta
    if name == "random":
        return random_split(len(data), seed)
    if name == "temporal":
        return temporal_split(m["t_first"])
    if name == "purged":
        return temporal_split(m["t_first"], m["duration"], gap_s=gap_min * 60)
    if name == "device":
        return device_split(m["device"], seed)
    raise ValueError(name)


def ints(s):
    return tuple(int(x) for x in s.split(",") if x.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="purged", choices=["random", "temporal", "purged", "device"])
    ap.add_argument("--gap-min", type=float, default=15.0, help="purged split embargo, minutes")
    ap.add_argument("--label-field", default="app")
    ap.add_argument("--hold-out", default="", help="comma-separated class names never trained on")
    ap.add_argument("--max-len", type=int, default=32)
    # model
    ap.add_argument("--mixer", default="ssm", choices=["ssm", "attn", "lstm"])
    ap.add_argument("--attn-pos", default="rope_time", choices=["sinusoidal", "rope_index", "rope_time"])
    ap.add_argument("--context-mode", default="film", choices=["film", "concat", "none"])
    ap.add_argument("--measured-dt", type=int, default=1)
    ap.add_argument("--discretization", default="zoh", choices=["zoh", "impulse"])
    ap.add_argument("--stats", type=int, default=1, help="use the flow-statistics stream if present")
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--d-state", type=int, default=4)
    ap.add_argument("--n-layers", type=int, default=3)
    # training
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--steps", type=int, default=800, help="steps per epoch")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--sampler", default="balanced", choices=["balanced", "shuffled"])
    ap.add_argument("--classes-per-batch", type=int, default=0, help="0 = all classes")
    ap.add_argument("--per-class", type=int, default=15)
    ap.add_argument("--augment", type=float, default=1.0, help="0 disables channel augmentation")
    ap.add_argument("--prefix-ks", default="", help="e.g. 4,8,16 -- train on streaming prefixes")
    ap.add_argument("--ctx-window", type=int, default=8, help="packets the context is estimated from")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--max-fusion", type=int, default=0, help="cap TorchInductor fusion (Metal limit)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0, help="training seed (init, sampling, augmentation)")
    ap.add_argument("--split-seed", type=int, default=0,
                    help="split seed, kept separate from --seed: an earlier version used one seed "
                         "for both, so a 'seed variance' run silently held out a different phone")
    a = ap.parse_args()

    t0 = time.time()
    data = PackedFlows(a.data, max_len=a.max_len, label_field=a.label_field, use_stats=bool(a.stats))
    split = build_split(data, a.split, a.gap_min, a.split_seed)
    held = [data.classes.index(c) for c in a.hold_out.split(",") if c.strip()]
    if held:
        split = hold_out_classes(split, data.y, held)
    print(f"[{a.out}] {len(data):,} flows, {len(data.classes)} classes, "
          f"stats={data.n_stats}, loaded in {time.time() - t0:.0f}s")
    print(f"  {split.summary()}")

    known = [i for i in range(len(data.classes)) if i not in held]
    cfg = EncoderConfig(d_model=a.d_model, d_state=a.d_state, n_layers=a.n_layers,
                        n_classes=len(data.classes), context_mode=a.context_mode,
                        use_measured_dt=bool(a.measured_dt), discretization=a.discretization,
                        mixer=a.mixer,
                        attn_pos=a.attn_pos, n_stats=data.n_stats)
    tc = TrainConfig(epochs=a.epochs, steps_per_epoch=a.steps, lr=a.lr, sampler=a.sampler,
                     classes_per_batch=a.classes_per_batch or len(known), per_class=a.per_class,
                     augment_strength=a.augment, prefix_ks=ints(a.prefix_ks),
                     ctx_window=a.ctx_window or None, ema_decay=a.ema, compile=bool(a.compile),
                     max_fusion=a.max_fusion,
                     device=a.device, seed=a.seed)
    res = train(data, split, cfg, tc, a.out)

    dev = pick_device(a.device)
    model, feat, ck = load_run(a.out, dev)
    if a.compile:
        model = torch.compile(model)
    p = predict(model, data, split.test, feat, dev, with_embeddings=False)
    pred = p["logits"].argmax(1)
    out = Path(a.out)
    np.savez_compressed(out / "test_preds.npz", idx=split.test, y=p["y"],
                        logits=p["logits"].astype(np.float16))
    if split.novel.size:
        pn = predict(model, data, split.novel, feat, dev, with_embeddings=False)
        np.savez_compressed(out / "novel_preds.npz", idx=split.novel, y=pn["y"],
                            logits=pn["logits"].astype(np.float16))
    summary = {
        "data": a.data, "args": vars(a), "split": split.summary(), "classes": data.classes,
        "held_out": [data.classes[i] for i in held], "best_epoch": ck["epoch"],
        "best_val_acc": res["best_val_acc"], "test_acc": accuracy(p["y"], pred),
        "test_macro_f1": macro_f1(p["y"], pred), "n_params": res["n_params"],
        "train_seconds": res["train_seconds"], "total_seconds": round(time.time() - t0, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[{a.out}] TEST acc={summary['test_acc']:.4f} macro-F1={summary['test_macro_f1']:.4f}"
          f"  (best epoch {ck['epoch']}, {summary['total_seconds']:.0f}s total)")


if __name__ == "__main__":
    main()
