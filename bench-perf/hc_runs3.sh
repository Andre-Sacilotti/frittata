#!/bin/bash
# hc_runs3.sh: the down read's RPW x residency bound (STRATA_GR_DOWN_MB), the up read's prefetch on; every output against
# the default kernels' (RPW 4, no bound, no prefetch)
cd /home/andre/strata/wt/strata-qwen4-perf
S=/tmp/claude-1000/-home-andre-strata/2555e29c-7226-496d-8a69-eaca1d30e78b/scratchpad
for T in 2 1; do
  printf "default        "; STRATA_GR_DOWN_RPW=4 bench-perf/hc_bench $T 40 80 $S/hc3_T${T}_ref.bin
  for r in 1 2 4; do
    for mb in 0 2 3 4; do
      printf "RPW=%s MB=%s UP_PF " $r $mb
      STRATA_GR_DOWN_RPW=$r STRATA_GR_DOWN_MB=$mb STRATA_GR_UP_PF=1 bench-perf/hc_bench $T 40 80 $S/hc3_T${T}_x.bin | sed 's/ (best.*reads)//'
      cmp -s $S/hc3_T${T}_ref.bin $S/hc3_T${T}_x.bin || echo "   OUTPUTS DIFFER"
    done
  done
done
