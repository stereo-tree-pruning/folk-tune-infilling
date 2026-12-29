#!/bin/bash
# networks from right to left (r) and with gaps (m), ten folds each, two processes at a time; then their tables for the families and the simulated singers
P=${P:-python}; L=results/logs; export PYTHONIOENCODING=utf-8
one() { for i in 1 2 3; do [ -s results/net_$2$1.pt ] && break; $P src/infill.py train $1 $2 6000 > $L/infill_$1$2.log 2>&1; done; for d in results results/semi_whole results/semi_past results/semi_half; do for i in 1 2 3; do [ -s $d/inf$1_$2.pkl ] || $P src/infill.py tables $1 $2 $d >> $L/infill_$1$2.log 2>&1; done; done; }
(for k in 0 1 2 3 4 5 6 7 8 9; do one r $k; done) & (for k in 0 1 2 3 4 5 6 7 8 9; do one m $k; done) & wait
tail -qn 1 $L/infill_??.log; echo finished
# fits: infill.py fit results 400; T5_OUT=results/semi_X infill.py fit results/semi_X 200 isolated for X in whole, past, half; then table_infill.py
