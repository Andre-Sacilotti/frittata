#!/bin/bash
# single user (parallel 1) at 512K and 1M with the perf recipe; then whether 2 slots of 512K start
cd /home/andre/strata/wt/strata-qwen4-perf
until grep -q "LONG DONE" bench-perf/long1.txt 2>/dev/null; do sleep 20; done
H=(--drop=--mtp '--arg=--mtp /home/andre/strata/models/Qwen4-35B-A3B-GGUF/mtp/rt-slim' --env STRATA_ROUTE_WIN=1 --env STRATA_GRAPH_PRIO=1
   --env STRATA_ROUTER_FAST=1 --layer-split 22 --env STRATA_BATCH_SIDE_MIXER=1 --drop=--mtp-draft-vocab
   '--arg=--mtp-draft-vocab /home/andre/strata/wt/strata-qwen4-perf/terminal/data/draft_vocab_enpt.bin' --env STRATA_PIPE_PLE_PREFETCH=1
   --env STRATA_PLE_AFTER_LAUNCH=1 --env STRATA_GR_DOWN_RPW=1 --env STRATA_GR_UP_PF=1 --env STRATA_B6_WARP=4 --env STRATA_EXP_CH=9
   --env STRATA_MMVQ_IL_PF=3 --env 'STRATA_MMVQ_IL_ROWS=13:2:0,0,2,2,2;13:3:0,0,2,2,2;13:4:0,0,2,2,2' --env STRATA_PIPED_LOOKUP=1)
OUT=bench-perf/long2.txt; rm -f $OUT
run() {  # name ctx size parallel
    python3 bench-perf/run_arm.py "$1" --exe opt "${H[@]}" --drop=--max-context "--arg=--max-context $2" --parallel "$4" \
        --ready-s 900 --lease-s 3600 \
        --load-cmd "python3 bench-perf/long_ctx.py {url} --phases 5 --size $3 --max-tokens 512 --json bench-perf/results/$1.long.json" \
        > bench-perf/logs/$1.arm.out 2>&1
    { echo "== $1 (max-context $2, parallel $4)"; grep -E "^## |^   |\[$1\]|rror|RAM avail" bench-perf/logs/$1.arm.out
      grep -h "pinned RAM\|VRAM free with everything\|expert cache .* slots\|KV streaming: [0-9]* of\|WARNING\|out of memory\|cannot\|refus" bench-perf/logs/$1.log | sort | uniq -c | head -12; } >> $OUT
}
run S512 524288 500000 1
run S1M 1048576 1000000 1
run D512 524288 500000 2
echo "SOLO DONE" >> $OUT
