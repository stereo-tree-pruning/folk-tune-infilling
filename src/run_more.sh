#!/bin/bash
# robustness: other networks and other samples; run from the top folder after run_rest.sh
P=python; L=results/logs; export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=2 T5_SETS=isolated,all
need() { f=$1; shift; for i in 1 2 3; do [ -s "$f" ] && return 0; "$@"; done; [ -s "$f" ] || { echo "MISSING $f"; return 1; }; }
nets() { t=$1; export T5_NETTAG=$1 T5_NET=$2 T5_TAG=_net$1; cp results/chg.pkl results/chg_net$1.pkl; for k in 0 1 2 3 4 5 6 7 8 9; do need results/net_${k}$t.pt $P src/exp.py train $k $3 $t; need results/cht_net${t}_$k.pkl $P src/choice.py tables $k; done; need results/choice_net$t.json $P src/choice.py fit 200; }
sample() { export T5_TAG=_$1 T5_VOTES=$2 T5_NEAR=$3; need results/chg_$1.pkl $P src/choice.py cons; for k in 0 1 2 3 4 5 6 7 8 9; do need results/cht_$1_$k.pkl $P src/choice.py tables $k; done; need results/choice_$1.json $P src/choice.py fit 200; }
(nets s 64,2,4 3000) > $L/net_s.log 2>&1 &
( (sample v2 2 2); (sample v5 5 2); (sample n1 3 1); (sample n3 3 3) ) > $L/samples.log 2>&1 &
wait
(nets b 192,4,6 6000) > $L/net_b.log 2>&1 &
(nets l 256,6,8 6000) > $L/net_l.log 2>&1 &
wait; grep -h "^isolated\|^all:\|MISSING\|Error\|val nll" $L/net_[sbl].log $L/samples.log | cut -c1-260; echo finished
