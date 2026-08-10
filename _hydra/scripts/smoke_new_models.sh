#!/usr/bin/env bash
set -euo pipefail
CITY="${1:-abakan}"
python train.py -m experiment=deepi2t,deepi2t_vec,deepist_vec city="$CITY" device=cuda smoke_test=true
