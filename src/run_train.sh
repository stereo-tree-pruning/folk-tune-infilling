#!/bin/bash
# ten folds, two at a time; run from the top folder after exp.py prep, folds.py (write, links) and choice.py cons
P=python; L=results/logs; export PYTHONIOENCODING=utf-8
one() { for i in 1 2 3; do [ -s results/sur_$1.pkl ] && break; $P src/exp.py train $1 6000 > $L/train_$1.log 2>&1; done; for i in 1 2 3; do [ -s results/cht_$1.pkl ] || $P src/choice.py tables $1 >> $L/tab_$1.log 2>&1; [ -s results/cht_time_$1.pkl ] || T5_TAG=_time $P src/choice.py tables $1 >> $L/tab_$1.log 2>&1; [ -s results/ref_$1.pkl ] || $P src/ret.py refs $1 >> $L/tab_$1.log 2>&1; done; }
for z in "0 2 4 6 8" "1 3 5 7 9"; do (for k in $z; do one $k; done) & done; wait; tail -qn 1 $L/train_?.log $L/tab_?.log; echo trained
