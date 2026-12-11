#!/bin/bash
# the whole acceptance test under one GPU lease: sampled texts, teacher-forced tap dumps, the offline drafter
S=/tmp/claude-1000/s/294722349171/scratchpad/df2
NAMES=${NAMES:-code_py refactor explain math}
for n in $NAMES; do echo "== gen $n"; $S/run_df2.sh gen $n 1536 $((1000 + ${#n})); done
/home/andre/anaconda3/bin/python3 -I $S/split_ids.py $S/work gen $(echo $NAMES | tr ' ' ',') || exit 1
for n in $NAMES; do echo "== tap $n"; $S/run_df2.sh tap $n; ls -la $S/work/tap_$n.bin; done
cd $S && /home/andre/anaconda3/bin/python3 -I df2_eval.py $S/work $(echo $NAMES | tr ' ' ',') --gpu 1 &&
  /home/andre/anaconda3/bin/python3 -I df2_eval.py $S/work $(echo $NAMES | tr ' ' ',') --gpu 1 --blocks 4,6,8 \
    --vocab /home/andre/strata/wt/strata-qwen4-df2/terminal/data/draft_vocab_enpt.bin --tag _enpt
