"""Decode speed of one session on a server, the four acceptance prompts, the opencode sampling (temperature 1, top-p 0.95, top-k 20).

usage: speed.py URL MODEL [--reps 2] [--max 1024] [--tag NAME] [--out FILE.jsonl]
Prints per request the server's timings: decode tok/s, prompt tokens, drafts proposed / accepted.
"""
import argparse, json, statistics, sys, time, urllib.request

PROMPTS = json.load(open("/tmp/claude-1000/s/294722349171/scratchpad/df2/mk_prompts_text.json"))


def chat(url, model, text, max_tokens, seed):
    body = {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "stream": True,
            "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": seed}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    timings, usage, n_chunks = None, None, 0
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                j = json.loads(data)
            except ValueError:
                continue
            timings = j.get("timings") or timings
            usage = j.get("usage") or usage
            n_chunks += 1
    return timings or {}, usage or {}, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url"); ap.add_argument("model")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--max", type=int, default=1024)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--names", default="code_py,refactor,explain,math")
    a = ap.parse_args()
    rows = []
    for rep in range(a.reps):
        for name in a.names.split(","):
            t, u, wall = chat(a.url, a.model, PROMPTS[name], a.max, 1000 + rep)
            row = {"tag": a.tag, "name": name, "rep": rep, "decode_tps": t.get("predicted_per_second"), "n": t.get("predicted_n"),
                   "prompt_n": t.get("prompt_n"), "draft_n": t.get("draft_n"), "draft_ok": t.get("draft_n_accepted"), "wall_s": round(wall, 1)}
            rows.append(row)
            print(json.dumps(row), flush=True)
    by = {}
    for r in rows:
        if r["decode_tps"]:
            by.setdefault(r["name"], []).append(r["decode_tps"])
    allv = [v for vs in by.values() for v in vs]
    print("%s median per prompt: %s; all: median %.1f mean %.1f" % (a.tag, {k: round(statistics.median(v), 1) for k, v in by.items()},
                                                                    statistics.median(allv), statistics.mean(allv)), flush=True)
    if a.out:
        with open(a.out, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
