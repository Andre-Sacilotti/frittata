#!/usr/bin/env python3
"""Load generator for the arms: C streamed clients at once, production sampling by default, optional long prefix.

    python3 bench-opt/load.py URL --clients 1,2 --rounds 3 --max-tokens 512 [--greedy] [--long 230000 --long-clients 0]

Per request: decode tok/s = completion tokens / (total - time to first token).  Writes --json with every request.
"""
import argparse, json, random, statistics, sys, threading, time, urllib.request
from pathlib import Path

sys.path.insert(0, "/home/andre/strata/wt/strata-qwen4-opt/terminal/tools")
sys.path.insert(0, "/home/andre/strata/engine/qwen4")

PROMPTS = [
    "Write a Python module that implements an LRU cache with TTL expiry, thread safety and unit tests. Explain the design.",
    "Write a clear, well organised essay of about 800 words on how a mechanical watch keeps time. Plain prose, no lists.",
    "Implement a TypeScript function that parses a cron expression and returns the next 5 run times. Include tests.",
    "Explain step by step how TCP congestion control works (slow start, AIMD, fast recovery), with a worked example.",
    "Write a Rust CLI that walks a directory tree and prints the 20 largest files, using rayon. Explain each part.",
    "Write a clear essay of about 800 words on the history of lighthouses and how their lenses worked. No lists.",
    "Refactor this idea into Go: a worker pool with context cancellation, bounded queue and graceful shutdown. Show code.",
    "Describe how a B-tree insert and delete work, then write a compact Python implementation with comments.",
]


def make_prefix(n_tokens: int, seed: int) -> str:
    rnd = random.Random(seed)
    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa".split()
    # measured on this tokenizer: 150K asked gave 219K tokens, so one word+number is ~3.2 tokens
    n = int(n_tokens / 3.2)
    return " ".join(rnd.choice(words) + str(rnd.randint(0, 99)) for _ in range(n))


def one(url, model, i, prompt, a, res):
    body = {"model": model, "stream": True, "max_tokens": a.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "stream_options": {"include_usage": True}}
    if a.greedy:
        body["temperature"] = 0
    else:
        body.update({"temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k})
    if not a.think:
        body["reasoning_effort"] = "none"
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first, n, err, ptoks = None, 0, None, None
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                d = line[5:].strip()
                if d == "[DONE]":
                    break
                try:
                    j = json.loads(d)
                except ValueError:
                    continue
                for ch in j.get("choices", []):
                    dl = ch.get("delta", {})
                    if (dl.get("content") or "") + (dl.get("reasoning_content") or ""):
                        if first is None:
                            first = time.perf_counter() - t0
                        n += 1
                if j.get("usage"):
                    n = j["usage"].get("completion_tokens", n)
                    ptoks = j["usage"].get("prompt_tokens", ptoks)
    except Exception as e:  # noqa: BLE001
        err = repr(e)
    tot = time.perf_counter() - t0
    res[i] = {"first": first, "tokens": n, "total": tot, "err": err, "prompt_tokens": ptoks,
              "decode_tps": n / max(tot - (first or 0), 1e-6)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--model", default="qwen4-35b-a3b-q2-262k")
    ap.add_argument("--clients", default="1,2")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--long", type=int, default=0, help="prefix this many (approx.) tokens of filler")
    ap.add_argument("--long-clients", default="all", help="'all' or comma list of client indices that get the prefix")
    ap.add_argument("--stagger", type=float, default=0.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    nonce = str(int(time.time()))
    out = []
    for c in [int(x) for x in a.clients.split(",")]:
        rows = []
        for rd in range(a.rounds):
            res, th = {}, []
            t0 = time.perf_counter()
            for i in range(c):
                p = f"[req {nonce}-{c}-{rd}-{i}] " + PROMPTS[(i + rd * c) % len(PROMPTS)]
                if a.long and (a.long_clients == "all" or str(i) in a.long_clients.split(",")):
                    p = (f"[doc {nonce}-{c}-{rd}-{i}]\n" + make_prefix(a.long, hash((nonce, c, rd, i)) & 0xffff)
                         + "\n\nIgnore the filler above. " + p)
                t = threading.Thread(target=one, args=(a.url, a.model, i, p, a, res))
                t.start()
                th.append(t)
                if a.stagger:
                    time.sleep(a.stagger)
            for t in th:
                t.join()
            wall = time.perf_counter() - t0
            toks = sum(r["tokens"] for r in res.values())
            errs = [r["err"] for r in res.values() if r["err"]]
            rows.append({"round": rd, "wall": wall, "tokens": toks, "reqs": [res[i] for i in sorted(res)], "errors": errs})
            print(f"c={c} r={rd}: " + "  ".join(f"#{i} p{res[i]['prompt_tokens']} {res[i]['tokens']}t ttft {res[i]['first'] or 0:.1f}s "
                                                 f"dec {res[i]['decode_tps']:.1f}" for i in sorted(res))
                  + (f"  ERR {errs[:1]}" if errs else ""), flush=True)
        dec = [q["decode_tps"] for r in rows for q in r["reqs"] if not q["err"] and q["tokens"] > 16]
        agg = [sum(q["tokens"] for q in r["reqs"]) / max(max(q["total"] - (q["first"] or 0) for q in r["reqs"]), 1e-6)
               for r in rows]
        ttft = [q["first"] for r in rows for q in r["reqs"] if q["first"] is not None]
        s = {"clients": c, "decode_per_req_med": statistics.median(dec) if dec else None,
             "decode_per_req_min": min(dec) if dec else None,
             "decode_agg_med": statistics.median(agg), "ttft_med": statistics.median(ttft) if ttft else None,
             "errors": sum(len(r["errors"]) for r in rows), "rounds": rows}
        out.append(s)
    print("\nclients  decode/req med (min)   decode agg   ttft med  errors")
    for s in out:
        print(f"{s['clients']:>7}  {s['decode_per_req_med'] or 0:>8.1f} ({s['decode_per_req_min'] or 0:5.1f})"
              f"   {s['decode_agg_med']:>10.1f}   {s['ttft_med'] or 0:>7.2f}  {s['errors']}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
