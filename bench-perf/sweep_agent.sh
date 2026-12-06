#!/bin/bash
# sweep_agent.sh OUT.txt "name|exe|extra run_arm args" ...   Each arm: the agent-like load (a file rewritten with a small change).
cd /home/andre/strata/wt/strata-qwen4-perf
out=$1; shift
for spec in "$@"; do
  IFS='|' read -r name exe extra <<< "$spec"
  eval "set -- $extra"
  python3 bench-perf/run_arm.py "$name" --exe "$exe" "$@" \
    --load-cmd "python3 bench-perf/agent_load.py {url} --clients 1,2 --rounds 2 --json bench-perf/results/$name.agent.json" \
    > bench-perf/logs/$name.arm.out 2>&1
  { echo "== $name: $extra"; grep -E "agent load|\[$name\]|rror" bench-perf/logs/$name.arm.out;
    grep -h -E "proposals kept|lookup" bench-perf/logs/$name.log | tail -2 | cut -c1-200; } >> "$out"
done
echo "SWEEP DONE" >> "$out"
