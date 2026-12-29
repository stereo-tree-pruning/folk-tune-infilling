#!/bin/bash
# other traditions (xtrad.py); run from the top folder. Two processes share the GPU.
P=python; export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=2; mkdir -p results/logs
one() { c=$1; X="$P src/xtrad.py"
  [ -s results/x_$c/prep.json ] || $X prep $c; for k in 0 1 2 3 4; do [ -s results/x_$c/net_$k.json ] || $X net $c $k; done
  $X cons $c && $X tables $c 0,1,2,3,4 && $X fit $c 200; $X ngram $c 0,1,2,3,4 && $X fit $c 200 ng
  for m in whole past half none; do $X semi $c $m && $X cons ${c}_$m && $X tables ${c}_$m 0,1,2,3,4 && $X fit ${c}_$m 200; done; echo "finished $c"; }
one en > results/logs/x_en.log 2>&1 &
(one nl; one jp) > results/logs/x_nljp.log 2>&1 &
wait; echo finished
