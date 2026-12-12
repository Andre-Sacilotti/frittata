# FRITTATA benchmarks

The scripts behind the tables in the top-level [README](../../README.md). They talk to any OpenAI-compatible server,
so the same harness measures FRITTATA, Strata, llama.cpp and Project Maya.

| file | what it does |
|---|---|
| `make_prompts.py` | builds `prompts.json` from this repo's own files at the fork commit: 5 short prompts and 3 long ones (code, docs, both) |
| `prompts.json` | the prompts every engine got |
| `bench.py` | decode and prefill speed of one session, timed on the client (see the README's "How it was measured") |
| `summarize.py` | the markdown tables from `bench.py` result files |
| `kl/set.json` | 8 chat prompts and 256 forced continuation tokens each (Qwen4 token ids, chat template applied) |
| `kl/set-long.json` | the long-prompt check: 2 prompts of 15,734 and 18,112 tokens, 256 forced tokens each |
| `kl/make_long_corpus.py` | builds `set-long.json`'s prompts from `prompts.json` (then `force_check.py gen`, see its docstring) |
| `kl/score_llamacpp.py` | teacher-forced top log-probabilities from a llama.cpp server (`/completion`, `n_probs`) |
| `kl/score_maya.py` | the same from Project Maya's Qwen4 engine (its `GEN ... logprobs=20` line protocol) |
| `kl/kl_table.py` | KL(reference ‖ engine) over the reference's top-k tokens and top-1 agreement |
| `results/*.jsonl` | the raw speed results behind the README's tables, one JSON line per request (both passes) |
| `results/engines/` | each compared engine's exact command line and run config (local paths replaced by `<models>` etc.) |
| `results/kl/` | each engine's top-20 log-probabilities on `kl/set.json` (gzip) |
| `results/kl-long/` | the same on `kl/set-long.json`: llama.cpp, FRITTATA, and FRITTATA with the 04/12 prompt path |
| `results/*0412-prefill*` | FRITTATA before it took upstream Strata's prompt path (README, "What was changed", item 4) |

For FRITTATA and Strata the KL scores come from `terminal/tools/force_check.py score` (the engine's real decode path,
with the drafter's windows and the forced tokens in place of the sampled ones):

```bash
FC_TOPK=64 python3 terminal/tools/force_check.py score RUN.json frittata/bench/kl/set.json out.tsv
```

where `RUN.json` holds the engine's `exe`, `args`, `env` and `cwd`.

To rebuild the README's KL table from the saved scores:

```bash
cd frittata/bench/results/kl
python3 ../../kl/kl_table.py --ref llama.cpp=llamacpp-unsloth-b13146.tsv.gz FRITTATA=frittata.tsv.gz \
    Maya=project-maya.tsv.gz "Strata MTP=strata-upstream-mtp.tsv.gz"
```

and the speed tables:

```bash
cd frittata/bench/results
python3 ../summarize.py FRITTATA=frittata.jsonl "Strata MTP=strata-upstream-mtp.jsonl" llama.cpp=llamacpp-unsloth-b13146.jsonl
```

## Reproducing a speed row

Start the server you want to measure with 262,144 tokens of context and one slot, then:

```bash
python3 frittata/bench/bench.py http://127.0.0.1:PORT --label NAME --model MODEL_ID --out results/NAME.jsonl
python3 frittata/bench/summarize.py "NAME=results/NAME.jsonl"
```

`bench.py` runs the 5 short prompts `--reps` times (1024 tokens out) and the 3 long prompts `--long-reps` times
(256 tokens out), with the model card's thinking-mode sampling and a fixed seed per run. The README's tables have 5
short and 3 long runs per engine, from two passes: `--reps 2`, then `--rep-start 2 --reps 3 --long-reps 2` (new
seeds). FRITTATA's current row is one pass, `--reps 5 --long-reps 3`
(the same short-prompt seeds). `summarize.py` takes both files of an engine (`NAME=a.jsonl,b.jsonl`) and prints mean / median per cell.
Runs at temperature 1 vary: the sampled text, and with it the drafter's hit rate, changes from run to run.
