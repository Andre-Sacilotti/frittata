#!/usr/bin/env python3
"""Greedy answers to fixed English prompts, one at a time, to tell whether a change altered the output.

    greedy_check.py run URL OUT.json [--max-tokens 200]
    greedy_check.py cmp BASE.json CAND.json      # per prompt: identical, or the first differing character
"""
import json, sys, urllib.request

PROMPTS = [
    "Write a Python function that merges two sorted lists into one sorted list. Include a short docstring.",
    "Explain in three paragraphs why the sky looks blue during the day and red at sunset.",
    "List ten practical tips for reducing memory usage in a large C++ program.",
    "A train leaves at 9:40 and travels 230 km at 92 km/h. When does it arrive? Show the steps.",
    "Write a short story (about 150 words) about a lighthouse keeper who finds a message in a bottle.",
    "Return a JSON object describing three fictional books, each with title, author, year and a one-line summary.",
]


def ask(url, prompt, max_tokens):
    body = {"model": "qwen4-35b-a3b-q2-262k", "stream": False, "max_tokens": max_tokens, "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
            "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        j = json.loads(r.read())
    return j["choices"][0]["message"].get("content") or ""


def main():
    if sys.argv[1] == "run":
        url, out = sys.argv[2], sys.argv[3]
        mt = int(sys.argv[sys.argv.index("--max-tokens") + 1]) if "--max-tokens" in sys.argv else 200
        res = [ask(url, p, mt) for p in PROMPTS]
        json.dump(res, open(out, "w"), indent=1)
        print(f"greedy: {len(res)} answers -> {out}")
    else:
        a, b = json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
        same = 0
        for i, (x, y) in enumerate(zip(a, b)):
            if x == y:
                same += 1
                print(f"  prompt {i}: identical ({len(x)} chars)")
            else:
                k = next((j for j in range(min(len(x), len(y))) if x[j] != y[j]), min(len(x), len(y)))
                print(f"  prompt {i}: differs at char {k} of {len(x)}: {x[max(0,k-20):k+25]!r} vs {y[max(0,k-20):k+25]!r}")
        print(f"identical {same}/{len(a)}")


if __name__ == "__main__":
    main()
