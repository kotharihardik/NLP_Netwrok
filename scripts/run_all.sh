#!/bin/bash
# Every trained model behind the reported numbers, in one resumable queue.
# Each ablate.py call skips arms that already have a summary.json.
set -u
cd "$(dirname "$0")/.."
python3 scripts/ablate.py --grid mirage --only main
python3 scripts/ablate.py --grid cesnet
python3 scripts/ablate.py --grid mirage
# only announce completion if every arm really produced its summary
missing=$(python3 - <<'PY'
import sys; sys.path.insert(0, "scripts")
from pathlib import Path
from ablate import GRIDS
print(" ".join(f"{g}/{n}" for g, c in GRIDS.items() for n, _, _ in c["arms"]
               if not Path(f"artifacts/runs/{g}/{n}/summary.json").exists()))
PY
)
if [ -z "$missing" ]; then echo "ALL DONE"; else echo "INCOMPLETE: $missing"; fi
