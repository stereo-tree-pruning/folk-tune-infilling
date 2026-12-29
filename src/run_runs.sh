#!/bin/bash
# runs of one, two and three neighbouring changes, real and simulated; the isolated changes without and with inserted notes. Run from the top folder after run_round2.sh
P=python; L=results/logs; export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=2
need() { f=$1; shift; for i in 1 2 3; do [ -s "$f" ] && return 0; "$@"; done; [ -s "$f" ] || { echo "MISSING $f"; return 1; }; }
real() { export T5_TAG=_run; need results/chg_run.pkl $P src/choice.py cons; for k in 0 1 2 3 4 5 6 7 8 9; do need results/cht_run_$k.pkl cp results/cht_$k.pkl results/cht_run_$k.pkl; done; for n in 1 2 3; do need results/runs_run_$n.pkl $P src/runs.py tables $n; done; need results/runs_run.json $P src/runs.py fit 200; T5_SETS=isolated,iso_whole,iso_inserted need results/choice_run.json $P src/choice.py fit 200; unset T5_TAG; }
simulated() { O=results/runs_$1; need $O/tunes.pkl $P src/runs.py sim $1 $O; export T5_OUT=$O; need $O/chg.pkl $P src/choice.py cons; for n in 1 2 3; do need $O/runs_$n.pkl $P src/runs.py tables $n; done; need $O/runs.json $P src/runs.py fit 200; unset T5_OUT; }
case "$1" in real) real;; *) simulated $1;; esac
