#!/usr/bin/env bash
# Full pipeline: raw EV WATTS CSVs -> panel -> models -> explanations -> README.
# Usage: ./run.sh /path/to/evwatts.public
set -euo pipefail
RAW="${1:?pass the folder containing evwatts.public.*.csv}"
python -I src/build_panel.py "$RAW" outputs
python -I src/train.py outputs 28 | tee outputs/train_log.txt
python -I src/explain.py outputs figures
python -I src/make_readme.py outputs README.md
