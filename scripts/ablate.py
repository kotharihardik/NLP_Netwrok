"""Ablation grid: every design choice switched off one at a time, then tested.

Each arm is the main command plus ONE flag, trained with the identical budget,
split and seed, so a difference is attributable to that flag.  Arms run
sequentially (one device; concurrent arms would starve each other unequally)
and the script is resumable -- an arm with a summary.json is not re-run.

After training, every arm is compared with the main model on the SAME test
flows: a paired bootstrap 95% interval on the accuracy difference, and an exact
McNemar test on the flows where exactly one of the two models is right.  A
component "earns its place" only if removing it costs accuracy by an interval
that excludes zero -- not because its point estimate moved.

    python scripts/ablate.py --grid cesnet
    python scripts/ablate.py --grid mirage
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import torch

from flowprism.eval.metrics import log_prior, macro_f1, prior_correction
from flowprism.eval.significance import bootstrap_ci, mcnemar, paired_bootstrap

GRIDS = {
    "cesnet": {
        "base": ["--data", "artifacts/real/flows_cesnet_2day.npz", "--split", "purged",
                 "--max-len", "30", "--epochs", "16", "--steps", "1000", "--per-class", "15"],
        "arms": [
            ("main",          [],                                   "full model"),
            ("ctx_none",      ["--context-mode", "none"],           "FiLM context removed"),
            ("ctx_concat",    ["--context-mode", "concat"],         "context concatenated at the head"),
            ("uniform_dt",    ["--measured-dt", "0"],               "SSM ignores measured gaps"),
            ("impulse",       ["--discretization", "impulse"],      "impulse-invariant, not ZOH"),
            ("no_stats",      ["--stats", "0"],                     "sequence only, no flow statistics"),
            ("no_aug",        ["--augment", "0"],                   "no channel augmentation"),
            ("shuffled",      ["--sampler", "shuffled"],            "i.i.d. batches, not class x hour"),
            ("no_ema",        ["--ema", "0"],                       "no weight averaging"),
            ("attn_sin",      ["--mixer", "attn", "--attn-pos", "sinusoidal"], "attention, index PE"),
            ("attn_rope_idx", ["--mixer", "attn", "--attn-pos", "rope_index"], "attention, RoPE over index"),
            ("attn_rope_time", ["--mixer", "attn", "--attn-pos", "rope_time"], "attention, RoPE over time"),
            ("lstm",          ["--mixer", "lstm"],                  "LSTM mixer (classic recurrent baseline)"),
        ],
    },
    "mirage": {
        "base": ["--data", "artifacts/real/flows_mirage.npz", "--split", "device",
                 "--max-len", "32", "--epochs", "40", "--steps", "300", "--per-class", "12",
                 "--prefix-ks", "4,8,16"],
        "arms": [
            ("main",          [],                                   "full model"),
            ("no_prefix",     ["--prefix-ks", ""],                  "no prefix augmentation"),
            ("ctx_none",      ["--context-mode", "none"],           "FiLM context removed"),
            ("uniform_dt",    ["--measured-dt", "0", "--max-fusion", "16"], "SSM ignores measured gaps"),
            ("impulse",       ["--discretization", "impulse"],      "impulse-invariant, not ZOH"),
            ("no_aug",        ["--augment", "0"],                   "no channel augmentation"),
            ("attn_sin",      ["--mixer", "attn", "--attn-pos", "sinusoidal"], "attention, index PE"),
            ("attn_rope_idx", ["--mixer", "attn", "--attn-pos", "rope_index"], "attention, RoPE over index"),
            ("attn_rope_time", ["--mixer", "attn", "--attn-pos", "rope_time"], "attention, RoPE over time"),
            ("lstm",          ["--mixer", "lstm"],                  "LSTM mixer (classic recurrent baseline)"),
            ("main_seed1",    ["--seed", "1", "--split-seed", "0"], "seed variance (same split)"),
            ("main_seed2",    ["--seed", "2", "--split-seed", "0"], "seed variance (same split)"),
        ],
    },
}


def wait_for_disk(min_gb: float = 3.0):
    """macOS swap lives on the same disk; under memory pressure it grew until a
    checkpoint write failed and every later arm died instantly.  Wait instead."""
    while shutil.disk_usage(".").free / 1e9 < min_gb:
        print(f"  low disk ({shutil.disk_usage('.').free / 1e9:.1f} GB free) -- waiting", flush=True)
        time.sleep(120)


def run_arm(out: Path, args: list[str]) -> bool:
    if (out / "summary.json").exists():
        return True
    wait_for_disk()
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-u", "scripts/train.py", "--out", str(out)] + args
    print(f"\n=== {out.name} ===\n  {' '.join(args)}", flush=True)
    t0 = time.time()
    with open(out / "train.log", "w") as log:
        r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    ok = r.returncode == 0 and (out / "summary.json").exists()
    print(f"  {'done' if ok else 'FAILED'} in {(time.time() - t0) / 60:.1f} min", flush=True)
    return ok


def bayes_pred(run: Path, logits: np.ndarray) -> np.ndarray:
    """Decision rule for the NATURAL class distribution, the same for every arm.

    An arm trained with the class-balanced sampler estimates the balanced
    posterior, so its raw argmax is not the Bayes rule for real traffic;
    adding log(prior) (tau = 1, the theoretical correction -- not a value tuned
    on test) makes it one.  An arm trained on natural i.i.d. batches already
    estimates the natural posterior (tau = 0).  Comparing raw argmaxes across
    the two would compare different estimands -- this project's ablation table
    did exactly that until the `shuffled` arm exposed it.
    """
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    tau = 1.0 if ck["train_cfg"]["sampler"] == "balanced" else 0.0
    return prior_correction(logits, log_prior(ck["train_counts"]), tau).argmax(1)


def compare(root: Path, arms) -> list[dict]:
    ref = np.load(root / "main" / "test_preds.npz")
    y = ref["y"]
    p_main = ref["logits"].astype(np.float32).argmax(1)
    b_main = bayes_pred(root / "main", ref["logits"].astype(np.float32))
    rows = []
    for name, _, why in arms:
        f = root / name / "test_preds.npz"
        if not f.exists():
            continue
        p = np.load(f)
        assert np.array_equal(p["idx"], ref["idx"]), f"{name}: different test flows"
        logits = p["logits"].astype(np.float32)
        pred, bpred = logits.argmax(1), bayes_pred(root / name, logits)
        s = json.loads((root / name / "summary.json").read_text())
        row = {"arm": name, "what": why, "params": s["n_params"],
               "minutes": round(s["train_seconds"] / 60, 1),
               "acc": bootstrap_ci(y, pred), "macro_f1": macro_f1(y, pred),
               "bayes_acc": bootstrap_ci(y, bpred), "bayes_macro_f1": macro_f1(y, bpred)}
        if name != "main":
            row["vs_main"] = paired_bootstrap(y, pred, p_main)
            row["mcnemar"] = mcnemar(y, pred, p_main)
            row["bayes_vs_main"] = paired_bootstrap(y, bpred, b_main)
            row["bayes_mcnemar"] = mcnemar(y, bpred, b_main)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True, choices=sorted(GRIDS))
    ap.add_argument("--root", default="")
    ap.add_argument("--only", default="", help="comma-separated arm names")
    ap.add_argument("--table-only", action="store_true")
    a = ap.parse_args()
    g = GRIDS[a.grid]
    root = Path(a.root or f"artifacts/runs/{a.grid}")
    only = {s for s in a.only.split(",") if s}
    arms = [x for x in g["arms"] if not only or x[0] in only]
    if not a.table_only:
        for name, flags, _ in arms:
            for attempt in range(2):           # one retry: a transient failure (disk, OOM) should not end the grid
                try:
                    if run_arm(root / name, g["base"] + flags):
                        break
                except OSError as exc:
                    print(f"  {name}: {exc}", flush=True)
                wait_for_disk()
    if not (root / "main" / "test_preds.npz").exists():
        print("no main arm yet -- nothing to compare")
        return
    rows = compare(root, g["arms"])
    (root / "ablation.json").write_text(json.dumps(rows, indent=2))
    for key, title in (("", "raw argmax"), ("bayes_", "Bayes decision rule (the fair comparison)")):
        print(f"\n[{title}]\n{'arm':15s} {'acc':>7s} {'95% CI':>15s} {'macroF1':>8s} {'d vs main':>10s}"
              f" {'95% CI':>17s} {'McNemar p':>10s}")
        for r in rows:
            acc = r[key + "acc"]
            line = (f"{r['arm']:15s} {acc['value']*100:6.2f}% [{acc['lo']*100:5.2f},{acc['hi']*100:5.2f}]"
                    f" {r[key + 'macro_f1']*100:7.2f}%")
            if key + "vs_main" in r:
                v, m = r[key + "vs_main"], r[key + "mcnemar"]
                line += (f" {v['diff']*100:+9.2f} [{v['lo']*100:+6.2f},{v['hi']*100:+6.2f}]"
                         f" {m['p_value']:10.2g}{'  *' if v['significant'] else ''}")
            print(line)
    print(f"\nwrote {root / 'ablation.json'}   (* = 95% paired interval excludes zero)")


if __name__ == "__main__":
    main()
