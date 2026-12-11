# DFlash2 on Qwen4: the scripts behind docs/QWEN4_35B.md section 14

They ran from a scratch folder (`S=` at the top of each, and the paths in `df2-s6c50.json`): set it to this folder
or a copy before running again.

- `mk_prompts.py`, `run_df2.sh gen|tap`, `split_ids.py`, `accept.sh`: the sampled texts and their block-input taps
  (one GPU, CLI), `df2_eval.py`: the offline acceptance (batched torch drafter over the taps), `eval_results.json`
- `serve_test.sh` / `sweep.sh` (under `bench-perf/with_lease.py`): the parity test, then a server from a config
  (`df2-s6c50.json`: the production Q2 config, one slot, `"drafting": "dflash2"` with the pack, `user_args` for
  `--spec` / `--draft-conf`), `speed.py` against it, `clockwatch.sh` around it; `speed.jsonl`: every request measured
