#!/usr/bin/env python3
"""An agent-like decode load: each client sends a source file and asks for the whole file back with a small change,
as a coding agent's write/edit step does.  Most of the answer repeats the prompt, which is where prompt-lookup drafts
pay; the answer is sampled with the production settings (temperature 1.0, top_p 0.95, top_k 20).

    agent_load.py URL [--clients 1,2] [--rounds 2] [--max-tokens 1400] [--json OUT]
"""
import argparse, json, statistics, threading, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["terminal/tools/draft_vocab.py", "bench-perf/run_arm.py", "bench-perf/load.py", "bench-perf/park_test.py"]
ASK = ("Add a --verbose command-line flag to this program that prints a short progress line at each major step. "
       "Output the complete updated file in a single Python code block and nothing else.")


def one(url, i, a, out):
    src = (ROOT / FILES[i % len(FILES)]).read_text()[:9000]
    body = {"model": "qwen4-35b-a3b-q2-262k", "stream": True, "max_tokens": a.max_tokens, "temperature": 1.0,
            "top_p": 0.95, "top_k": 20, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": f"```python\n{src}\n```\n\n{ASK}"}],
            "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = None
    n = 0
    usage = {}
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            try:
                j = json.loads(line[5:].strip())
            except ValueError:
                continue
            for ch in j.get("choices", []):
                if ch.get("delta", {}).get("content"):
                    if first is None:
                        first = time.perf_counter()
            if j.get("usage"):
                usage = j["usage"]
    t1 = time.perf_counter()
    n = usage.get("completion_tokens") or 0
    out[i] = {"ttft": (first or t1) - t0, "tokens": n, "decode_tps": n / max(1e-6, t1 - (first or t1)),
              "prompt_tokens": usage.get("prompt_tokens")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--clients", default="1,2")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=1400)
    ap.add_argument("--json")
    a = ap.parse_args()
    res = {}
    print("agent load: clients  decode/req med (min)   decode agg   tokens med")
    for c in [int(x) for x in a.clients.split(",")]:
        rows = []
        for rd in range(a.rounds):
            out = {}
            th = [threading.Thread(target=one, args=(a.url, rd * c + i, a, out)) for i in range(c)]
            for t in th:
                t.start()
            for t in th:
                t.join()
            rows.extend(out.values())
        d = [r["decode_tps"] for r in rows]
        agg = statistics.median(d) * c
        print(f"agent load: {c:7d}  {statistics.median(d):8.1f} ({min(d):6.1f})   {agg:10.1f}   "
              f"{statistics.median(r['tokens'] for r in rows):6.0f}", flush=True)
        res[c] = rows
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
