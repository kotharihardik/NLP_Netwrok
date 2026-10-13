#!/bin/bash
# Second stage, after scripts/run_all.sh: open-set runs, CPU baselines, every
# evaluation behind the README, and the figures. Resumable: finished steps
# are skipped. GPU jobs run one at a time so timings stay comparable.
set -u
cd "$(dirname "$0")/.."
until grep -qE "ALL DONE|INCOMPLETE" artifacts/runs/run_all.log 2>/dev/null; do sleep 60; done
# arms added to the grids after run_all.sh started (e.g. cesnet/impulse)
python3 scripts/ablate.py --grid cesnet >> artifacts/runs/run_all.log 2>&1
python3 scripts/ablate.py --grid mirage >> artifacts/runs/run_all.log 2>&1

train_if_missing () {   # $1 = out dir, rest = train.py args
  out=$1; shift
  [ -f "$out/summary.json" ] || python3 -u scripts/train.py --out "$out" "$@" > "$out.log" 2>&1
}
eval_if_missing () {    # $1 = run dir, rest = evaluate.py flags
  run=$1; shift
  [ -f "$run/evaluation.json" ] || python3 -u scripts/evaluate.py --run "$run" "$@" > "$run/evaluate.log" 2>&1
}

# open-set: classes never seen in training (not even validation)
mkdir -p artifacts/runs/mirage artifacts/runs/cesnet
train_if_missing artifacts/runs/mirage/openset --data artifacts/real/flows_mirage.npz \
  --split device --max-len 32 --epochs 40 --steps 300 --per-class 12 --prefix-ks 4,8,16 \
  --hold-out "com.spotify.music,com.viber.voip,air.com.hypah.io.slither"
train_if_missing artifacts/runs/cesnet/openset --data artifacts/real/flows_cesnet_2day.npz \
  --split purged --max-len 30 --epochs 16 --steps 1000 --per-class 15 \
  --hold-out "Games,Music"

# evaluations
eval_if_missing artifacts/runs/cesnet/main --all
eval_if_missing artifacts/runs/cesnet/no_stats --counterfactual --calibration
eval_if_missing artifacts/runs/cesnet/openset --openset --calibration
eval_if_missing artifacts/runs/mirage/main --all
for arm in ctx_none no_aug no_prefix attn_rope_time; do
  eval_if_missing artifacts/runs/mirage/$arm --robustness --prefix --probe
done
eval_if_missing artifacts/runs/mirage/openset --openset --calibration

# CPU-only work
[ -f artifacts/runs/cesnet/gbdt.json ] || python3 scripts/baselines.py --dataset cesnet > artifacts/runs/cesnet/gbdt.log 2>&1
[ -f artifacts/runs/cesnet/audit.json ] || python3 scripts/audit_data.py --dataset cesnet --run artifacts/runs/cesnet/main > artifacts/runs/cesnet/audit.log 2>&1
python3 scripts/audit_data.py --dataset mirage --run artifacts/runs/mirage/main > artifacts/runs/mirage/audit.log 2>&1
python3 scripts/ablate.py --grid cesnet --table-only > artifacts/runs/cesnet/ablation_table.txt 2>&1
python3 scripts/ablate.py --grid mirage --table-only > artifacts/runs/mirage/ablation_table.txt 2>&1
python3 scripts/plots.py > artifacts/figs/plots.log 2>&1
echo "AFTER DONE"
