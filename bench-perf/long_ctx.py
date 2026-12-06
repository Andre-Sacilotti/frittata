#!/usr/bin/env python3
"""Long-context phases against one engine, with per-token timestamps.

    long_ctx.py URL [--phases 1234] [--json OUT]

  1  one client, ~180K-token prompt (prefill rate, decode at 180K)
  2  a ~180K prompt and, 3 s later, a short one asking for a long answer: what the short client gets while the long
     prompt is read (time to first token, tokens/s during the read and after), and what the read costs
  3  two ~110K prompts at once
  4  one ~230K prompt (near the 262K slot)
  6  two ~110K prompts, the second sent when the first starts answering, both asking for a long answer: the rate of
     each while both decode at that depth
  5  one prompt of --size tokens with a needle (a passphrase) at 25% of it: prefill, decode at that depth, and
     whether the answer finds the passphrase
Filler text as bench-perf/load.py (unique per request, so no conversation cache hits); temperature 1.0, top_p 0.95,
top_k 20, thinking off.
"""
import argparse, json, random, statistics, threading, time, urllib.request

MODEL = "qwen4-35b-a3b-q2-262k"
SHORT = "Write a detailed, step-by-step guide to setting up a home vegetable garden, covering soil, seeds, watering and pests."
ASK = "Summarize in two sentences what kind of text the filler above is, then list five uses of the NATO phonetic alphabet."


def filler(n_tokens, seed):
    rnd = random.Random(seed)
    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa".split()
    return " ".join(rnd.choice(words) + str(rnd.randint(0, 99)) for _ in range(int(n_tokens / 3.2)))


def stream(url, prompt, max_tokens, out):
    body = {"model": MODEL, "stream": True, "max_tokens": max_tokens, "temperature": 1.0, "top_p": 0.95, "top_k": 20,
            "messages": [{"role": "user", "content": prompt}], "stream_options": {"include_usage": True},
            "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    out["t0"] = time.perf_counter()
    out["ts"], out["err"], out["usage"], out["text"] = [], None, {}, []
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
                        out["ts"].append(time.perf_counter())
                        out["text"].append(dl.get("content") or "")
                if j.get("usage"):
                    out["usage"] = j["usage"]
    except Exception as e:  # noqa: BLE001
        out["err"] = repr(e)
    out["t1"] = time.perf_counter()


def summary(o):
    ts = o["ts"]
    n = o["usage"].get("completion_tokens") or len(ts)
    p = o["usage"].get("prompt_tokens")
    ttft = ts[0] - o["t0"] if ts else None
    # tokens (usage) over the time from the first token to the end, as bench-perf/load.py and the server's "done" line;
    # a stream chunk can carry more than one token, so counting chunks reads low
    dec = (n - 1) / (o["t1"] - ts[0]) if len(ts) > 2 and n > 1 else None
    return {"prompt_tokens": p, "tokens": n, "ttft": ttft, "prefill_tps": p / ttft if p and ttft else None,
            "decode_tps": dec, "err": o["err"]}


def rate(ts, a, b):
    k = sum(1 for t in ts if a <= t < b)
    return k / (b - a) if b > a else None


def run(url, specs):
    """specs: list of (delay_s, prompt, max_tokens); all start from one clock."""
    outs = [dict() for _ in specs]
    th = []
    for (delay, prompt, mt), o in zip(specs, outs):
        t = threading.Thread(target=stream, args=(url, prompt, mt, o))
        th.append((delay, t))
    t0 = time.perf_counter()
    for delay, t in th:
        while time.perf_counter() - t0 < delay:
            time.sleep(0.01)
        t.start()
    for _, t in th:
        t.join()
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--phases", default="1234")
    ap.add_argument("--size", type=int, default=230000, help="phase 4's prompt (approx. tokens)")
    ap.add_argument("--max-tokens", type=int, default=512, help="phase 4's answer")
    ap.add_argument("--json")
    a = ap.parse_args()
    nonce = str(time.time_ns())
    res = {}

    def doc(n, tag):
        return f"[doc {nonce}-{tag}]\n" + filler(n, hash((nonce, tag)) & 0xffff) + "\n\nIgnore the filler above. " + ASK

    if "1" in a.phases:
        o = run(a.url, [(0, doc(180000, "p1"), 512)])[0]
        s = summary(o)
        res["phase1"] = s
        print(f"## phase 1, one ~180K prompt: {s['prompt_tokens']} prompt tokens, TTFT {s['ttft']:.1f} s "
              f"({s['prefill_tps']:.0f} tok/s prefill), decode {s['decode_tps']:.1f} tok/s over {s['tokens']} tokens"
              + (f"  ERR {s['err']}" if s["err"] else ""), flush=True)
    if "2" in a.phases:
        lo, sh = run(a.url, [(0, doc(180000, "p2"), 512), (3.0, f"[req {nonce}-p2s] " + SHORT, 3000)])
        L, S = summary(lo), summary(sh)
        read_end = lo["ts"][0] if lo["ts"] else lo["t1"]          # the long prompt's first token: its read is over
        s_first = sh["ts"][0] if sh["ts"] else None
        during = rate(sh["ts"], s_first, read_end) if s_first and s_first < read_end else None
        long_dec_end = lo["ts"][-1] if lo["ts"] else read_end
        both = rate(sh["ts"], read_end, min(long_dec_end, sh["ts"][-1])) if sh["ts"] else None
        after = rate(sh["ts"], long_dec_end, sh["ts"][-1]) if sh["ts"] and sh["ts"][-1] > long_dec_end + 1 else None
        # the short client's longest gap between tokens while the long prompt was read
        gaps = [b - x for x, b in zip(sh["ts"], sh["ts"][1:]) if x < read_end]
        res["phase2"] = {"long": L, "short": S, "short_tps_during_read": during, "short_tps_both_decoding": both,
                         "short_tps_after_long": after, "short_max_gap_during_read": max(gaps) if gaps else None,
                         "short_tokens_during_read": sum(1 for t in sh["ts"] if t < read_end)}
        p = res["phase2"]
        f = lambda x, fmt="{:.1f}": "-" if x is None else fmt.format(x)
        print(f"## phase 2, ~180K prompt + a short one 3 s later:\n"
              f"   long:  {L['prompt_tokens']} prompt tokens, TTFT {f(L['ttft'])} s ({f(L['prefill_tps'], '{:.0f}')} tok/s prefill), "
              f"decode {f(L['decode_tps'])} tok/s" + (f"  ERR {L['err']}" if L["err"] else "") + "\n"
              f"   short: TTFT {f(S['ttft'], '{:.2f}')} s, {p['short_tokens_during_read']} tokens during the read at "
              f"{f(during)} tok/s (longest gap {f(p['short_max_gap_during_read'], '{:.2f}')} s), "
              f"{f(both)} tok/s while both decode, {f(after)} tok/s alone after, {S['tokens']} tokens"
              + (f"  ERR {S['err']}" if S["err"] else ""), flush=True)
    if "3" in a.phases:
        outs = run(a.url, [(0, doc(110000, "p3a"), 512), (0, doc(110000, "p3b"), 512)])
        ss = [summary(o) for o in outs]
        res["phase3"] = ss
        print("## phase 3, two ~110K prompts together: " + "  |  ".join(
            f"#{i} {s['prompt_tokens']} tok, TTFT {s['ttft']:.1f} s, decode {s['decode_tps']:.1f} tok/s" +
            (f" ERR {s['err']}" if s["err"] else "") for i, s in enumerate(ss)), flush=True)
    if "4" in a.phases:
        o = run(a.url, [(0, doc(a.size, "p4"), a.max_tokens)])[0]
        s = summary(o)
        res["phase4"] = s
        if s["ttft"] is None:
            print(f"## phase 4, one ~{a.size // 1000}K prompt: no answer  ERR {s['err']}", flush=True)
        else:
          print(f"## phase 4, one ~{a.size // 1000}K prompt: {s['prompt_tokens']} prompt tokens, TTFT {s['ttft']:.1f} s "
              f"({s['prefill_tps']:.0f} tok/s prefill), decode {s['decode_tps']:.1f} tok/s over {s['tokens']} tokens"
              + (f"  ERR {s['err']}" if s["err"] else ""), flush=True)
    if "5" in a.phases:
        rnd = random.Random(time.time_ns())
        pw = f"{rnd.choice(['amber', 'cobalt', 'violet', 'scarlet'])}-{rnd.choice(['falcon', 'otter', 'walrus', 'heron'])}-{rnd.randint(1000, 9999)}"
        body = filler(a.size, hash((nonce, "p5")) & 0xffff).split(" ")
        k = len(body) // 4
        doc5 = (f"[doc {nonce}-p5]\n" + " ".join(body[:k]) + f" . The secret passphrase is {pw} . " + " ".join(body[k:])
                + "\n\nSomewhere in the filler above there is one sentence that is not filler: it gives a secret passphrase. "
                  "Reply with the passphrase on the first line, then say in one sentence what the rest of the text is.")
        o = run(a.url, [(0, doc5, a.max_tokens)])[0]
        s = summary(o)
        txt = "".join(o["text"])
        s["needle"], s["found"], s["answer_head"] = pw, pw in txt, txt[:300]
        res["phase5"] = s
        if s["ttft"] is None:
            print(f"## phase 5, ~{a.size // 1000}K prompt with a needle: no answer  ERR {s['err']}", flush=True)
        else:
            print(f"## phase 5, ~{a.size // 1000}K prompt with a needle at 25%: {s['prompt_tokens']} prompt tokens, "
                  f"TTFT {s['ttft']:.1f} s ({s['prefill_tps']:.0f} tok/s prefill), decode {s['decode_tps'] or 0:.1f} tok/s "
                  f"over {s['tokens']} tokens; passphrase {pw} {'FOUND' if s['found'] else 'NOT found'}"
                  + (f"  ERR {s['err']}" if s["err"] else "") + f"\n   answer: {txt[:200]!r}", flush=True)
    if "6" in a.phases:
        long_ask = ("Ignore the filler above. Write a long, detailed essay of at least 2500 words on the history of radio "
                    "communication, from the first experiments to modern digital radio.")
        def doc6(tag):
            return f"[doc {nonce}-{tag}]\n" + filler(110000, hash((nonce, tag)) & 0xffff) + "\n\n" + long_ask
        oa, ob = {}, {}
        ta = threading.Thread(target=stream, args=(a.url, doc6("p6a"), 4000, oa)); ta.start()
        while not oa.get("ts") and ta.is_alive():
            time.sleep(0.05)
        tb = threading.Thread(target=stream, args=(a.url, doc6("p6b"), 4000, ob)); tb.start()
        ta.join(); tb.join()
        A, B = summary(oa), summary(ob)
        w0 = ob["ts"][0] if ob["ts"] else None                       # both decode from B's first token
        w1 = min(oa["ts"][-1], ob["ts"][-1]) if oa["ts"] and ob["ts"] else None
        def both_rate(o, s):
            if w0 is None or w1 is None or w1 <= w0 + 2:
                return None
            k = sum(1 for x in o["ts"] if w0 <= x < w1)
            return k * (s["tokens"] / max(len(o["ts"]), 1)) / (w1 - w0)
        rA, rB = both_rate(oa, A), both_rate(ob, B)
        during = sum(1 for x in oa["ts"] if w0 is not None and x < w0) * (A["tokens"] / max(len(oa["ts"]), 1))
        rd = during / (w0 - oa["ts"][0]) if w0 and oa["ts"] and w0 > oa["ts"][0] + 1 else None
        res["phase6"] = {"a": A, "b": B, "both_a": rA, "both_b": rB, "both_window_s": (w1 - w0) if w0 and w1 else None,
                         "a_during_b_read": rd}
        f = lambda x, fmt="{:.1f}": "-" if x is None else fmt.format(x)
        print(f"## phase 6, two ~110K prompts, both answering long:\n"
              f"   A: {A['prompt_tokens']} tok, TTFT {f(A['ttft'])} s, {A['tokens']} tokens; {f(rd)} tok/s while B's prompt was read\n"
              f"   B: {B['prompt_tokens']} tok, TTFT {f(B['ttft'])} s after it was sent, {B['tokens']} tokens\n"
              f"   both decoding for {f(res['phase6']['both_window_s'])} s: A {f(rA)} tok/s, B {f(rB)} tok/s, "
              f"{f((rA or 0) + (rB or 0))} aggregate", flush=True)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
