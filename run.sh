#!/usr/bin/env bash
# Full pipeline: raw EV WATTS CSVs -> panel -> models -> analysis -> README.
# Usage: ./run.sh /path/to/evwatts.public
set -euo pipefail
RAW="${1:?pass the folder containing evwatts.public.*.csv}"
export PYTHONPATH="${PYTHONPATH:-}:src"
python -m evplug.build_panel "$RAW" outputs
python -m evplug.train outputs | tee outputs/train_log.txt
python -m evplug.explain outputs figures
python -m evplug.analysis outputs figures
python -m evplug.temporal outputs
python -m evplug.make_readme outputs README.md
