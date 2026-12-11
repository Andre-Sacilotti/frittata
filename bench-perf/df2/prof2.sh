#!/bin/bash
# under the GPU lease: one server per fixed window (--spec T, --draft-conf 0), traced with nsys (cuda, graph nodes) over 2 requests
S=/tmp/claude-1000/s/294722349171/scratchpad/df2
W=/home/andre/strata/wt/strata-qwen4-df2
NSYS=/usr/local/cuda-12.2/bin/nsys
cd $W
for T in ${TS:-4}; do
  for i in $(seq 1 60); do ss -ltn | grep -q ":18316 " || break; sleep 1; done
  echo "== T$T"
  $NSYS launch --session-new=df2T$T --trace=cuda --trace-fork-before-exec=true --cuda-graph-trace=node \
    /usr/bin/python3 terminal/serve/server.py --engine strata --config $S/prof/df2-T$T.json --host 127.0.0.1 --port 18316 --no-api-key --fit-max-tokens \
    > $S/prof/serve-T$T.log 2>&1 &
  SP=$!
  ok=0
  for i in $(seq 1 300); do
    if curl -s -m 2 http://127.0.0.1:18316/v1/models | grep -q '"id"'; then ok=1; break; fi
    if ! kill -0 $SP 2>/dev/null; then break; fi
    sleep 2
  done
  if [[ $ok == 1 ]]; then
    echo "ready after $((i * 2)) s"
    /home/andre/anaconda3/bin/python3 -I $S/speed.py http://127.0.0.1:18316 qwen4-df2-test --reps 1 --max 64 --names code_py --tag warm-T$T > /dev/null
    $NSYS start --session=df2T$T --force-overwrite=true --sample=none --cpuctxsw=none -o $S/prof/T$T
    $S/clockwatch.sh $S/prof/clk-T$T.txt -- /home/andre/anaconda3/bin/python3 -I $S/speed.py http://127.0.0.1:18316 qwen4-df2-test --reps 1 --max 384 --names code_py,math --tag prof-T$T --out $S/prof/speed.jsonl
    $NSYS stop --session=df2T$T
  else
    echo "server did not come up"; tail -20 $S/prof/serve-T$T.log
  fi
  $NSYS shutdown --session=df2T$T > /dev/null 2>&1
  kill -TERM $SP 2>/dev/null; wait $SP 2>/dev/null
  pkill -TERM -f "server.py --engine strata --config $S/prof/" 2>/dev/null
  pkill -TERM -f "build-df2/strata --serve" 2>/dev/null
  for i in $(seq 1 20); do pgrep -f "build-df2/strata --serve" > /dev/null || break; sleep 1; done
  pgrep -af "build-df2/strata --serve" | grep -v pgrep && echo "engine still running" || echo "engine stopped"
  ls -la $S/prof/T$T.nsys-rep 2>/dev/null | awk '{print "report", $5, "bytes"}'
done
