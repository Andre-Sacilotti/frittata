#!/bin/bash
# under the GPU lease: the drafter's parity test, then the DFlash2 test server on the layer split, one session, the speed client
S=/tmp/claude-1000/s/294722349171/scratchpad/df2
W=/home/andre/strata/wt/strata-qwen4-df2
CFG=${CFG:-$S/df2test.json}
TAG=${TAG:-df2}
if [[ ${PARITY:-1} == 1 ]]; then
  echo "== parity"
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $W/build-df2/dflash2_parity /home/andre/strata/models/Qwen4-35B-A3B-Dflash2/pack/qwen4-df2-q8.pack $S/parity_q4.bin 50 2>&1 | tail -14
fi
echo "== serve $TAG"
cd $W
/usr/bin/python3 terminal/serve/server.py --engine strata --config $CFG --host 127.0.0.1 --port 18316 --no-api-key --fit-max-tokens > $S/serve-$TAG.log 2>&1 &
SP=$!
ok=0
for i in $(seq 1 300); do
  if curl -s -m 2 http://127.0.0.1:18316/v1/models | grep -q '"id"'; then ok=1; break; fi
  if ! kill -0 $SP 2>/dev/null; then break; fi
  sleep 2
done
grep -E "drafting|dflash2|DFlash2|error|Error" $S/serve-$TAG.log | head -20
if [[ $ok == 1 ]]; then
  echo "== ready after $((i * 2)) s"
  $S/clockwatch.sh $S/clk-$TAG.txt -- /home/andre/anaconda3/bin/python3 -I $S/speed.py http://127.0.0.1:18316 qwen4-df2-test --reps ${REPS:-2} --max 1024 --tag $TAG --out $S/speed.jsonl
else
  echo "== server did not come up"; tail -30 $S/serve-$TAG.log
fi
kill -TERM $SP; wait $SP 2>/dev/null
sleep 3
pgrep -af "build-df2/strata" | grep -v pgrep && echo "engine still running" || echo "engine stopped"
