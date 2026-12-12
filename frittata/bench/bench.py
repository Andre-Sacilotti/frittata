#!/usr/bin/env python3
"""Decode and prefill speed of one session on any OpenAI-compatible server (FRITTATA, Strata, llama.cpp, Maya).

    python3 frittata/bench/bench.py URL --label NAME [--model ID] [--reps 2] [--rep-start 0] [--max 1024]
                                    [--long long_code,long_doc,long_mix] [--long-reps 1] [--long-max 256]
                                    [--out results.jsonl]

Every request is the same JSON for every server: one user message, streamed, thinking left at the model's default
(on, effort high), and the Qwen4 model card's thinking-mode sampling (temperature 1.0, top_p 0.95, top_k 20,
min_p 0, presence_penalty 0). Reasoning tokens count as decoded tokens.

Measured on the client, the same way for every server:
  prefill tok/s = prompt tokens / time to the first streamed token
  decode tok/s  = (completion tokens - 1) / (time of the last token - time of the first token)
Token counts come from the server's `usage` (or llama.cpp-style `timings`). The server's own `timings`, when it sends
them, are recorded beside (srv_decode_tps, srv_prefill_tps) but not used for the tables.
Each long prompt starts with a random line, so no server can reuse a cached prefix from an earlier request.
"""
import argparse
import json
import random
import statistics
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0}


def chat(url, model, text, max_tokens, seed):
    body = {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True}, "seed": seed, **SAMPLING}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = t_last = None
    usage, timings, pieces = {}, {}, 0
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                j = json.loads(data)
            except ValueError:
                continue
            usage = j.get("usage") or usage
            timings = j.get("timings") or timings
            for ch in j.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
                    pieces += 1
    wall = time.perf_counter() - t0
    p_tok = usage.get("prompt_tokens") or timings.get("prompt_n")
    c_tok = usage.get("completion_tokens") or timings.get("predicted_n")
    if timings.get("prompt_n") and timings.get("cache_n") is not None and not usage.get("prompt_tokens"):
        p_tok = timings["prompt_n"] + timings["cache_n"]
    row = {"prompt_tokens": p_tok, "completion_tokens": c_tok, "pieces": pieces, "wall_s": round(wall, 3),
           "ttft_s": round(t_first - t0, 3) if t_first else None,
           "srv_decode_tps": timings.get("predicted_per_second"), "srv_prefill_tps": timings.get("prompt_per_second"),
           "cache_n": timings.get("cache_n"), "draft_n": timings.get("draft_n"),
           "draft_accepted": timings.get("draft_n_accepted")}
    if t_first and t_last and c_tok and t_last > t_first:
        row["decode_tps"] = round((c_tok - 1) / (t_last - t_first), 2)
    if t_first and p_tok:
        row["prefill_tps"] = round(p_tok / (t_first - t0), 1)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--prompts", default=str(HERE / "prompts.json"))
    ap.add_argument("--short", default="code,refactor,explain,math,essay")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--rep-start", type=int, default=0, help="first run index (seed 1000+i short, 2000+i long): a later pass adds runs with new seeds")
    ap.add_argument("--long-reps", type=int, default=1)
    ap.add_argument("--max", type=int, default=1024)
    ap.add_argument("--long", default="long_code,long_doc,long_mix")
    ap.add_argument("--long-max", type=int, default=256)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    P = json.load(open(a.prompts))
    rows = []

    def emit(kind, name, rep, row):
        row = {"label": a.label, "kind": kind, "name": name, "rep": rep, **row}
        rows.append(row)
        print(json.dumps(row), flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(row) + "\n")

    for rep in range(a.rep_start, a.rep_start + a.reps):
        for name in [n for n in a.short.split(",") if n]:
            emit("short", name, rep, chat(a.url, a.model, P["short"][name], a.max, 1000 + rep))
    for rep in range(a.rep_start, a.rep_start + a.long_reps):
        for name in [n for n in a.long.split(",") if n]:
            nonce = f"Request {random.randrange(10 ** 9)}.\n\n"
            emit("long", name, rep, chat(a.url, a.model, nonce + P["long"][name], a.long_max, 2000 + rep))

    by = {}
    for r in rows:
        if r["kind"] == "short" and r.get("decode_tps"):
            by.setdefault(r["name"], []).append(r["decode_tps"])
    if by:
        allv = [v for vs in by.values() for v in vs]
        print(f"{a.label} decode mean per kind: " + ", ".join(f"{k} {statistics.mean(v):.1f}" for k, v in by.items())
              + f"; all {statistics.mean(allv):.1f}", flush=True)
    for r in rows:
        if r["kind"] == "long":
            print(f"{a.label} {r['name']}: {r['prompt_tokens']} tokens, prefill {r.get('prefill_tps')} tok/s, "
                  f"decode {r.get('decode_tps')} tok/s", flush=True)


if __name__ == "__main__":
    main()
