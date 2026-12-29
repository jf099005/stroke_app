#!/bin/bash
# Interactive stroke-highlighting web app.   bash run.sh [--run SL_s2] [--hair <spec>] [--image <photo>] [--port 7860] [--open]
# PYTHONPATH = P76154862 (highlighting.* / hair_algorithms.*) + ../highlighting/reconstruction (`recon`)
# + ../stroke_highlight (`stroke`: models, data, checkpoints) + ../view_keep (`viewkeep`) + this folder (`strokeapp`). The others are only imported.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$HERE/.." && pwd)"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/highlighting/reconstruction:$PROJECT_ROOT/stroke_highlight:$PROJECT_ROOT/view_keep:$HERE${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export CONTOUR_BENCH_ALLOW_GPU=1
PYTHON=${PYTHON:-$HOME/anaconda3/envs/hair_exp/bin/python}
exec "$PYTHON" -m strokeapp.app "$@"
