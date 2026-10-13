#!/bin/bash
# Third stage: evaluations that the ablation results made necessary.
#  - cesnet/no_aug: augmentation cost 0.74 clean points; does it buy robustness?
#  - mirage/uniform_dt: is the packet-count clock also better on a microsecond clock?
set -u
cd "$(dirname "$0")/.."
until grep -q "AFTER DONE" artifacts/runs/run_after.log 2>/dev/null; do sleep 60; done
# seed repeats on the SAME split (the first attempt changed the held-out phone)
python3 scripts/ablate.py --grid mirage --only main_seed1,main_seed2 >> artifacts/runs/run_all.log 2>&1
python3 scripts/ablate.py --grid mirage --table-only > artifacts/runs/mirage/ablation_table.txt 2>&1
python3 -u scripts/evaluate.py --run artifacts/runs/cesnet/no_aug --robustness > artifacts/runs/cesnet/no_aug/evaluate.log 2>&1
python3 -u scripts/evaluate.py --run artifacts/runs/mirage/uniform_dt --robustness --prefix --counterfactual > artifacts/runs/mirage/uniform_dt/evaluate.log 2>&1
python3 scripts/plots.py > artifacts/figs/plots.log 2>&1
echo "FINAL DONE"
