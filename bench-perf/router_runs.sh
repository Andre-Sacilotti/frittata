#!/bin/bash
# router_runs.sh: router_top10 variants 1 (fast), 3 (multi-block), 4 (multi-block serial path) for T = 1 2 4 8; bitwise vs 1
cd /home/andre/strata/wt/strata-qwen4-perf
S=/tmp/claude-1000/-home-andre-strata/2555e29c-7226-496d-8a69-eaca1d30e78b/scratchpad
for T in 1 2 4 8; do
  bench-perf/router_bench $T 1 40 300 $S/rt_${T}_1.bin
  for v in 3 4; do
    bench-perf/router_bench $T $v 40 300 $S/rt_${T}_$v.bin
    cmp -s $S/rt_${T}_1.bin $S/rt_${T}_$v.bin && echo "   bitwise the fast kernel's" || echo "   OUTPUTS DIFFER"
  done
done
