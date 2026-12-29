#!/bin/bash
# singers with a known look-ahead, a mixture of singers, and a Markov model instead of the network; run from the top folder after run_more.sh
P=python
L=results/logs; export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=2; mkdir -p $L
need() { f=$1; shift; for i in 1 2 3; do [ -s "$f" ] && return 0; "$@"; done; [ -s "$f" ] || { echo "MISSING $f"; return 1; }; }
semi() { O=results/semi_$1; need $O/tunes.pkl $P src/semi.py $1 $O; export T5_OUT=$O; need $O/chg.pkl $P src/choice.py cons; for k in 0 1 2 3 4 5 6 7 8 9; do need $O/cht_$k.pkl $P src/choice.py tables $k; done; need $O/choice.json $P src/choice.py fit 200; }
ng() { unset T5_OUT; cp results/chg.pkl results/chg_ng.pkl; for k in 0 1 2 3 4 5 6 7 8 9; do need results/cht_ng_$k.pkl $P src/ngram.py tables $k; done; T5_TAG=_ng T5_SETS=isolated,all need results/choice_ng.json $P src/choice.py fit 200; for k in 0 1 2 3 4 5 6 7 8 9; do $P src/ngram.py loss $k; done > $L/net_ng.log; }
(semi k3; semi k1; semi quarter) > $L/semi_k3k1.log 2>&1 &
(semi k6; ng) > $L/semi_k6_ng.log 2>&1 &
wait; for m in . semi_whole semi_past semi_half semi_quarter semi_k1 semi_k3 semi_k6; do T5_OUT=results/$m $P src/cost_k.py; done > $L/cost_k.log 2>&1
