"""Figures for the README, from the evaluation / ablation JSON (no retraining).

    python scripts/plots.py        # -> artifacts/figs/*.png

Palette: the first three categorical slots of a CVD-validated palette
(blue #2a78d6, orange #eb6834, aqua #1baf7a -- all-pairs CVD dE >= 9.2).
Aqua is under 3:1 contrast on the light surface, so every line is also
direct-labelled at its end and every multi-series chart has a legend.
Text uses ink colours, never series colours.  One y-axis per chart.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
FIGS = Path("artifacts/figs")


def style(ax, title, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    ax.figure.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def line(ax, x, y, i, label, end_label=True):
    ax.plot(x, y, color=SERIES[i], linewidth=2, solid_capstyle="round", label=label,
            marker="o", markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.5)
    if end_label:
        ax.annotate(label, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                    color=INK2, fontsize=8, va="center")


def ablation_forest(grid):
    rows = load(f"artifacts/runs/{grid}/ablation.json")
    if not rows:
        return
    # the fair comparison: every arm under the natural-distribution Bayes rule
    key = "bayes_vs_main" if any("bayes_vs_main" in r for r in rows) else "vs_main"
    rows = [r for r in rows if key in r]
    if not rows:
        return
    rows.sort(key=lambda r: r[key]["diff"])
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(rows) + 1.2))
    for k, r in enumerate(rows):
        v = r[key]
        d, lo, hi = 100 * v["diff"], 100 * v["lo"], 100 * v["hi"]
        ax.plot([lo, hi], [k, k], color=SERIES[0], linewidth=2, solid_capstyle="round")
        ax.plot(d, k, "o", markersize=8, markeredgewidth=2, markeredgecolor=SERIES[0],
                markerfacecolor=SERIES[0] if v["significant"] else SURFACE)
        right = d >= 0     # label on the side away from the zero line
        ax.annotate(f"{d:+.2f}", (hi if right else lo, k), xytext=(6 if right else -6, 0),
                    textcoords="offset points", va="center", ha="left" if right else "right",
                    fontsize=8, color=INK2)
    ax.axvline(0, color=INK2, linewidth=1)
    lo_all = min(100 * r[key]["lo"] for r in rows)
    hi_all = max(100 * r[key]["hi"] for r in rows)
    pad = 0.18 * (hi_all - lo_all) + 0.2           # room for the value labels on both sides
    ax.set_xlim(min(lo_all, 0) - pad, max(hi_all, 0) + pad)
    ax.set_yticks(range(len(rows)), [f"{r['arm']}  ({r['what']})" for r in rows])
    style(ax, "", "Δ accuracy vs full model (points, Bayes decision rule)\n"
          "paired 95% bootstrap CI · filled = CI excludes 0", "")
    fig.suptitle(f"{grid.upper()}: change in accuracy when one design choice is switched",
                 x=0.01, ha="left", color=INK, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGS / f"ablation_{grid}.png", dpi=160)
    plt.close(fig)


def robustness(grid="mirage", arms=(("main", "full model"), ("ctx_none", "no FiLM context"),
                                     ("no_aug", "no augmentation")), title=None):
    evs = [(load(f"artifacts/runs/{grid}/{a}/evaluation.json"), lbl) for a, lbl in arms]
    evs = [(e, l) for e, l in evs if e and "robustness" in e]
    if not evs:
        return
    kinds = [("jitter", "jitter σ (ms)", 1000), ("loss", "burst-loss entry prob. (%)", 100),
             ("rate", "gap scale factor (×)", 1)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, (k, xl, scale) in zip(axes, kinds):
        for i, (e, lbl) in enumerate(evs):
            xs = [float(x) * scale for x in e["robustness"][k]]
            line(ax, xs, [100 * v for v in e["robustness"][k].values()], i, lbl, end_label=(k == "rate"))
        if k == "rate":
            ax.set_xscale("log", base=2)
        style(ax, k, xl, "test accuracy (%)" if k == "jitter" else "")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower left")
    fig.suptitle(title or f"{grid.upper()}: accuracy under controlled impairment of real flows",
                 x=0.01, ha="left", color=INK, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGS / f"robustness_{grid}.png", dpi=160)
    plt.close(fig)


def prefix_curve(arms=(("main", "prefix-augmented"), ("no_prefix", "full flows only"))):
    evs = [(load(f"artifacts/runs/mirage/{a}/evaluation.json"), lbl) for a, lbl in arms]
    evs = [(e, l) for e, l in evs if e and "prefix" in e]
    if not evs:
        return
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for i, (e, lbl) in enumerate(evs):
        xs = [int(k) for k in e["prefix"]]
        line(ax, xs, [100 * v for v in e["prefix"].values()], i, lbl)
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs, [str(x) for x in xs])
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower right")
    style(ax, "Early decision: accuracy vs packets seen (MIRAGE, held-out phone)",
          "packets observed", "test accuracy (%)")
    fig.tight_layout()
    fig.savefig(FIGS / "prefix_mirage.png", dpi=160)
    plt.close(fig)


def prior_tradeoff(grid="cesnet"):
    e = load(f"artifacts/runs/{grid}/main/evaluation.json")
    if not e:
        return
    sw = e["prior_correction"]["val_sweep"]
    xs, ys = [100 * r["acc"] for r in sw], [100 * r["macro_f1"] for r in sw]
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.plot(xs, ys, color=SERIES[0], linewidth=2)
    for r, x, y in zip(sw, xs, ys):
        if r["tau"] in (0.0, 1.0) or abs(r["tau"] - 0.5) < 1e-9 or r is sw[-1]:
            ax.plot(x, y, "o", color=SERIES[0], markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5)
            ax.annotate(f"τ={r['tau']:g}", (x, y), xytext=(6, 4), textcoords="offset points",
                        fontsize=8, color=INK2)
    style(ax, "Prior correction: one knob, no retraining (CESNET val)",
          "accuracy (%)", "macro-F1 (%)")
    fig.tight_layout()
    fig.savefig(FIGS / "prior_tradeoff_cesnet.png", dpi=160)
    plt.close(fig)


def reliability(grid="cesnet"):
    e = load(f"artifacts/runs/{grid}/main/evaluation.json")
    if not e or "calibration" not in e:
        return
    rel = e["calibration"]["reliability"]
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color=INK2, linewidth=1)
    line(ax, [r["confidence"] for r in rel], [r["accuracy"] for r in rel], 0,
         f"after T={e['calibration']['temperature']:.2f}", end_label=False)
    c = e["calibration"]
    style(ax, "Reliability after temperature scaling",
          f"confidence  (ECE {c['ece_raw']:.3f} → {c['ece_scaled']:.3f})", "accuracy")
    fig.tight_layout()
    fig.savefig(FIGS / "reliability_cesnet.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    for g in ("cesnet", "mirage"):
        ablation_forest(g)
    robustness("mirage", title="MIRAGE, held-out phone: accuracy under controlled impairment of real flows")
    robustness("cesnet", arms=(("main", "memory clocked by time (ZOH)"),
                               ("uniform_dt", "memory clocked by packet count"),
                               ("no_aug", "ZOH, no augmentation")),
               title="CESNET: what the memory is clocked by decides what it is robust to")
    prefix_curve()
    prior_tradeoff()
    reliability()
    print("wrote", sorted(p.name for p in FIGS.glob("*.png")))
