#!/bin/bash
# sweep.sh OUT.txt "name|exe|extra run_arm args" ...   Each arm: speed with 1 and 2 clients, then greedy answers.
cd /home/andre/strata/wt/strata-qwen4-perf
out=$1; shift
for spec in "$@"; do
  IFS='|' read -r name exe extra <<< "$spec"
  eval "set -- $extra"
  python3 bench-perf/run_arm.py "$name" --exe "$exe" "$@" \
    --load-cmd "bash -c 'python3 bench-perf/load.py {url} --clients 1,2 --rounds ${SWEEP_ROUNDS:-3} --max-tokens 512 ${SWEEP_LOAD_EXTRA} && python3 bench-perf/greedy_check.py run {url} bench-perf/results/$name.greedy.json'" \
    > bench-perf/logs/$name.arm.out 2>&1
  { echo "== $name: $extra"; grep -E "^\s+[12] |\[$name\]|greedy:|rror" bench-perf/logs/$name.arm.out; } >> "$out"
done
echo "SWEEP DONE" >> "$out"
