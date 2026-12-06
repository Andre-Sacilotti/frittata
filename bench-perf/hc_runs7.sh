#!/bin/bash
cd /home/andre/strata/wt/strata-qwen4-perf
S=/tmp/claude-1000/-home-andre-strata/2555e29c-7226-496d-8a69-eaca1d30e78b/scratchpad
for T in 1 2 3 4; do
  STRATA_GR_DOWN_RPW=4 bench-perf/hc_bench $T 40 3 $S/hc7_T${T}_ref.bin > /dev/null
  printf "RPW1 PF        "; STRATA_GR_DOWN_RPW=1 STRATA_GR_UP_PF=1 bench-perf/hc_bench $T 40 80 | sed 's/ (best.*reads)//'
  for nb in 1 56 66 84 88 112 132; do
    printf "PS nb=%-4s     " $nb; STRATA_GR_DOWN_PS=$nb STRATA_GR_UP_PF=1 bench-perf/hc_bench $T 40 80 $S/hc7_T${T}_x.bin | sed 's/ (best.*reads)//'
    cmp -s $S/hc7_T${T}_ref.bin $S/hc7_T${T}_x.bin || echo "   OUTPUTS DIFFER"
  done
done
