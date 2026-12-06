#!/bin/bash
# hc_runs.sh: the HC read at T=1,2,4 with the down kernel's RPW 4/2/1, and each one's outputs against RPW 4's
cd /home/andre/strata/wt/strata-qwen4-perf
S=/tmp/claude-1000/-home-andre-strata/2555e29c-7226-496d-8a69-eaca1d30e78b/scratchpad
for T in 1 2 4; do
  for r in 4 2 1; do
    printf "RPW=%s " $r; STRATA_GR_DOWN_RPW=$r bench-perf/hc_bench $T 40 60 $S/hc_T${T}_r$r.bin
    [ $r != 4 ] && { cmp -s $S/hc_T${T}_r4.bin $S/hc_T${T}_r$r.bin && echo "   outputs bitwise RPW 4's" || echo "   OUTPUTS DIFFER"; }
  done
done
