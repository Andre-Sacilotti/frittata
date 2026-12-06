#!/bin/bash
# after the single-user runs: two users decoding together at ~110K (phase 6), production and the perf recipe
cd /home/andre/strata/wt/strata-qwen4-perf
until grep -q "SOLO DONE" bench-perf/long2.txt 2>/dev/null; do sleep 20; done
H=(--drop=--mtp '--arg=--mtp /home/andre/strata/models/Qwen4-35B-A3B-GGUF/mtp/rt-slim' --env STRATA_ROUTE_WIN=1 --env STRATA_GRAPH_PRIO=1
   --env STRATA_ROUTER_FAST=1 --layer-split 22 --env STRATA_BATCH_SIDE_MIXER=1 --drop=--mtp-draft-vocab
   '--arg=--mtp-draft-vocab /home/andre/strata/wt/strata-qwen4-perf/terminal/data/draft_vocab_enpt.bin' --env STRATA_PIPE_PLE_PREFETCH=1
   --env STRATA_PLE_AFTER_LAUNCH=1 --env STRATA_GR_DOWN_RPW=1 --env STRATA_GR_UP_PF=1 --env STRATA_B6_WARP=4 --env STRATA_EXP_CH=9
   --env STRATA_MMVQ_IL_PF=3 --env 'STRATA_MMVQ_IL_ROWS=13:2:0,0,2,2,2;13:3:0,0,2,2,2;13:4:0,0,2,2,2' --env STRATA_PIPED_LOOKUP=1)
OUT=bench-perf/long3.txt; rm -f $OUT
for n in L2-prod L2-perf; do
    if [ $n = L2-prod ]; then A=(--exe prod); else A=(--exe opt "${H[@]}"); fi
    python3 bench-perf/run_arm.py $n "${A[@]}" --load-cmd "python3 bench-perf/long_ctx.py {url} --phases 6 --json bench-perf/results/$n.long.json" \
        > bench-perf/logs/$n.arm.out 2>&1
    { echo "== $n"; grep -E "^## |^   |\[$n\]|rror" bench-perf/logs/$n.arm.out; grep -h "\[strata\] done:" bench-perf/logs/$n.server.log; } >> $OUT
done
echo "MORE DONE" >> $OUT
