#!/bin/bash
# clusters of changed notes of any shape: the corpus and the simulated singers who weigh the whole tune or only its past. Run from the top folder after run_runs.sh
P=${P:-python}; export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=2
need() { f=$1; shift; [ -s "$f" ] && return 0; "$@"; [ -s "$f" ] || { echo "MISSING $f"; return 1; }; }
one() { for k in mixed clean all; do need $1/blocks$2_$k.pkl $P src/blocks.py tables $k; need $1/blocks$2_$k.json $P src/blocks.py fit $k 200; done; }
export T5_TAG=_run; one results _run; unset T5_TAG
for s in past whole; do export T5_OUT=results/runs_$s; one results/runs_$s ""; unset T5_OUT; done
