#!/usr/bin/env bash
set -euo pipefail
CITY="${1:-abakan}"
python train.py -m "experiment=glob(*)" city="$CITY" device=cuda smoke_test=true
