#!/usr/bin/env python3
"""Agents taking turns: N conversations, each with its own ~L-token history, then a follow-up turn on every one.

    python3 bench-opt/park_test.py URL --convs 4 --tokens 30000 [--concurrency 2] [--rounds 2]

Turn 1 reads every conversation's prompt (cold).  Each later round sends every conversation's whole history plus a new
question, in the same order, `--concurrency` at a time.  A follow-up whose history the engine kept (live slot, parked in
RAM, or spilled to the SSD) only reads its new tokens: its time to first token shows which happened.
"""
import argparse, json, random, sys, threading, time, urllib.request

WORDS = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa".split()
QUESTIONS = ["Summarise the filler in one sentence, then name three words that appear in it.",
             "Write a short Python function that counts the words of a string. Keep it brief.",
             "Give two facts about lighthouses, one line each.",
             "Name the last word of the filler and say how sure you are."]


def filler(n_tokens, seed):
    rnd = random.Random(seed)
    return " ".join(rnd.choice(WORDS) + str(rnd.randint(0, 99)) for _ in range(int(n_tokens / 3.2)))


def ask(url, model, messages, max_tokens):
    body = {"model": model, "stream": True, "max_tokens": max_tokens, "temperature": 0,
            "messages": messages, "stream_options": {"include_usage": True},
            "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first, text, usage = None, [], {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            try:
                j = json.loads(line[5:].strip())
            except ValueError:
                continue
            for ch in j.get("choices", []):
                piece = ch.get("delta", {}).get("content") or ""
                if piece:
                    if first is None:
                        first = time.perf_counter() - t0
                    text.append(piece)
            if j.get("usage"):
                usage = j["usage"]
    return {"ttft": first, "total": time.perf_counter() - t0, "text": "".join(text),
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--model", default="qwen4-35b-a3b-q2-262k")
    ap.add_argument("--convs", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=30000)
    ap.add_argument("--rounds", type=int, default=2, help="follow-up rounds after the first turn")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--json")
    a = ap.parse_args()
    nonce = int(time.time())
    convs = [[{"role": "user", "content": f"[agent {i} {nonce}]\n" + filler(a.tokens, nonce * 31 + i)
                                          + "\n\n" + QUESTIONS[0]}] for i in range(a.convs)]
    log = []

    def run_round(rd):
        res = {}

        def one(i):
            r = ask(a.url, a.model, convs[i], a.max_tokens)
            res[i] = r

        order = list(range(a.convs))
        for k in range(0, len(order), a.concurrency):
            th = [threading.Thread(target=one, args=(i,)) for i in order[k:k + a.concurrency]]
            for t in th:
                t.start()
            for t in th:
                t.join()
        for i in order:
            r = res[i]
            convs[i].append({"role": "assistant", "content": r["text"]})
            convs[i].append({"role": "user", "content": QUESTIONS[(rd + 1) % len(QUESTIONS)]})
            log.append({"round": rd, "conv": i, **{k: v for k, v in r.items() if k != "text"}})
            print(f"round {rd} conv {i}: prompt {r['prompt_tokens']} ttft {r['ttft'] or 0:6.2f}s "
                  f"total {r['total']:6.2f}s  {r['text'][:50]!r}", flush=True)

    for rd in range(1 + a.rounds):
        run_round(rd)
    for rd in range(1 + a.rounds):
        t = [x["ttft"] for x in log if x["round"] == rd and x["ttft"] is not None]
        print(f"round {rd}: ttft median {sorted(t)[len(t) // 2]:.2f}s  max {max(t):.2f}s")
    if a.json:
        json.dump(log, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
