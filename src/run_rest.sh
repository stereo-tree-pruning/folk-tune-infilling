#!/bin/bash
# everything after the ten trainings; run from the top folder
P=python; L=results/logs; export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=2
need() { f=$1; shift; for i in 1 2 3; do [ -s "$f" ] && return 0; "$@"; done; [ -s "$f" ] || { echo "MISSING $f"; return 1; }; }   # a step that ended without its file is repeated
for i in $(seq 700); do n=0; for k in 0 1 2 3 4 5 6 7 8 9; do [ -s results/net_$k.pt ] && [ -s results/sur_$k.pkl ] && n=$((n+1)); done; [ $n = 10 ] && break; sleep 10; done; sleep 60
for k in 0 1 2 3 4 5 6 7 8 9; do need results/cht_$k.pkl $P src/choice.py tables $k; T5_TAG=_time need results/cht_time_$k.pkl $P src/choice.py tables $k; need results/ref_$k.pkl $P src/ret.py refs $k; done > $L/fill.log 2>&1
grep MISSING $L/fill.log && exit 1
$P src/choice.py fit 400 > $L/choice.log 2>&1; $P src/ret.py fit 400 > $L/ret.log 2>&1; T5_TAG=_time $P src/choice.py fit 400 > $L/choice_time.log 2>&1
echo "main results"; cut -c1-420 $L/choice.log; cut -c1-300 $L/ret.log
semi() { O=results/semi_$1; $P src/semi.py $1 $O; export T5_OUT=$O; $P src/choice.py cons; for k in 0 1 2 3 4 5 6 7 8 9; do need $O/cht_$k.pkl $P src/choice.py tables $k; need $O/ref_$k.pkl $P src/ret.py refs $k; done; $P src/choice.py fit 200; $P src/ret.py fit 200; }
for m in whole past near half run; do (semi $m) > $L/semi_$m.log 2>&1; done &
(for k in 0 1 2; do need results/net_${k}b.pt $P src/exp.py train $k 6000 b > $L/trainb_$k.log 2>&1; need results/gen_$k.pkl $P src/gen.py make $k 150; done > $L/gen.log 2>&1) &
wait; for m in whole past near half run; do echo "== semi-synthetic $m"; grep "families; \|^isolated\|^all\|change of\|MISSING\|Error" $L/semi_$m.log | cut -c1-420; done; cat $L/gen.log; echo finished
