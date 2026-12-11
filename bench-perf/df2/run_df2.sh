#!/bin/bash
# DFlash2 acceptance test, engine side, one GPU (the CLI has no layer split).  usage: run_df2.sh gen|tap NAME [MAXNEW] [SEED]
set -u
W=/tmp/claude-1000/s/294722349171/scratchpad/df2/work
M=/home/andre/strata/models/Qwen4-35B-A3B-GGUF
EXE=/home/andre/strata/wt/strata-qwen4-df2/build-df2/strata
MODE=$1 NAME=$2 MAXNEW=${3:-1536} SEED=${4:-1234}
BASE=(--pack $M/pack-trunk40-q2 --native $M/qwen4-35b-a3b-trunk40-q2.gguf --native-dense-gguf $M/qwen4-35b-a3b-trunk40-q2.gguf
  --ple-gguf $M/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf --expert-profile $M/expert-profile-qwen4.bin
  --expert-cache auto --prefill 4096 --max-context 8192 --kv int8 --vram-reserve-mib 512 --gpu 1)
export CUDA_DEVICE_ORDER=PCI_BUS_ID STRATA_NO_ARENA_THP=1 STRATA_ROUTE_WIN=1 STRATA_ROUTER_FAST=1 STRATA_GR_DOWN_RPW=1 STRATA_GR_UP_PF=1 \
  STRATA_B6_WARP=4 STRATA_EXP_CH=9 STRATA_MMVQ_IL_PF=3 "STRATA_MMVQ_IL_ROWS=13:2:0,0,2,2,2;13:3:0,0,2,2,2;13:4:0,0,2,2,2"
RUN=(systemd-run --user --scope -q -p MemoryMax=22G -p MemorySwapMax=0 --setenv=X=1)
cd /home/andre/strata/wt/strata-qwen4-df2
if [[ $MODE == gen ]]; then
  ids=$(cat $W/$NAME.prompt.ids)
  A=("${BASE[@]}" --spec 2
     --seed $SEED --temperature 1 --top-p 0.95 --top-k 20 --max-new $MAXNEW --stop-eos --tokens $ids)
elif [[ $MODE == tap ]]; then
  export STRATA_TAP_FILE=$W/tap_$NAME.bin STRATA_TAP_STYLE=block-input STRATA_TAP_LAYERS=19,23,27,31,35
  rm -f $STRATA_TAP_FILE
  n=$(tr ',' '\n' < $W/$NAME.rest.ids | wc -l)
  A=("${BASE[@]}" --spec 8 --spec-oracle $W/$NAME.rest.ids --spec-follow $W/$NAME.rest.ids --max-new $n --tokens $(cat $W/$NAME.first.ids))
else echo "bad mode"; exit 2; fi
t0=$(date +%s)
"${RUN[@]}" $EXE "${A[@]}" > $W/${MODE}_$NAME.txt 2> $W/${MODE}_$NAME.err
rc=$?
echo "EXIT $rc after $(( $(date +%s) - t0 )) s"
grep -E "^decode|^speculation|^window|^accepted|^mtp|^prefill" $W/${MODE}_$NAME.txt | cut -c1-240
