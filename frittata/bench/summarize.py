#!/usr/bin/env python3
"""Markdown tables from bench.py result files: the mean and the median of the runs in every cell.

    python3 frittata/bench/summarize.py "FRITTATA=results/frittata.jsonl,results/frittata.pass2.jsonl" "Strata (MTP)=..." ...
"""
import json
import statistics
import sys

SHORT = ["code", "refactor", "explain", "math", "essay"]
LONG = ["long_code", "long_doc", "long_mix"]


def load(paths):
    return [json.loads(l) for p in paths.split(",") for l in open(p) if l.strip()]


def cell(v, fmt):
    if not v:
        return "-"
    return f"{fmt.format(statistics.mean(v))} / {fmt.format(statistics.median(v))}"


def main():
    arms = [a.split("=", 1) for a in sys.argv[1:]]
    data = {name: load(paths) for name, paths in arms}
    n_short = {name: len([r for r in rows if r["kind"] == "short"]) for name, rows in data.items()}
    print(f"Decode, tok/s: mean / median of the runs (short prompts, 1024 tokens out; runs per engine: "
          + ", ".join(f"{k} {v}" for k, v in n_short.items()) + ")\n")
    print("| engine | " + " | ".join(SHORT) + " | all |")
    print("|---|" + "---:|" * (len(SHORT) + 1))
    for name, rows in data.items():
        cells, allv = [], []
        for k in SHORT:
            v = [r["decode_tps"] for r in rows if r["kind"] == "short" and r["name"] == k and r.get("decode_tps")]
            allv += v
            cells.append(cell(v, "{:.1f}"))
        print(f"| {name} | " + " | ".join(cells) + f" | **{cell(allv, '{:.1f}')}** |")
    for what, key, fmt in (("Prefill", "prefill_tps", "{:.0f}"), ("Decode", "decode_tps", "{:.1f}")):
        print(f"\n{what}, tok/s, long prompts: mean / median of the runs (256 tokens out)\n")
        print("| engine | " + " | ".join(LONG) + " |")
        print("|---|" + "---:|" * len(LONG))
        for name, rows in data.items():
            cells = [cell([r[key] for r in rows if r["kind"] == "long" and r["name"] == k and r.get(key)], fmt)
                     for k in LONG]
            print(f"| {name} | " + " | ".join(cells) + " |")
    toks, runs = {}, {}
    for rows in data.values():
        for r in rows:
            if r["kind"] == "long":
                toks.setdefault(r["name"], r["prompt_tokens"])
    for name, rows in data.items():
        runs[name] = len([r for r in rows if r["kind"] == "long"]) // len(LONG)
    print("\nprompt tokens: " + ", ".join(f"{k} {v}" for k, v in toks.items())
          + "; long runs per prompt: " + ", ".join(f"{k} {v}" for k, v in runs.items()))


if __name__ == "__main__":
    main()
