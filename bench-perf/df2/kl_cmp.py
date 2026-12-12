import json, math, sys
def load(tsv):
    meta = json.load(open(tsv + ".meta.json"))
    lines = open(tsv).read().split("\n")
    out = {}
    for it in meta["items"]:
        rows = {}
        for l in lines[it["first_line"]:it["end_line"]]:
            f = l.split("\t")
            if len(f) < 9: continue
            rows[int(f[0])] = {int(a): float(b) for a, b in (x.split(":") for x in f[8:])}
        out[it["id"]] = rows
    return out
def kl(a, b):
    tot = n = agree = 0
    for rid, ra in a.items():
        rb = b.get(rid, {})
        for pos, da in ra.items():
            db = rb.get(pos)
            if db is None: continue
            floor = min(db.values())
            # KL(a || b) over a's top k (the rest of a's mass is under e^min(a)), b's missing ids at b's k-th log-prob
            s = sum(math.exp(lp) * (lp - db.get(i, floor)) for i, lp in da.items())
            tot += s; n += 1
            agree += max(da, key=da.get) == max(db, key=db.get)
    return tot / max(n, 1), n, agree / max(n, 1)
arms = {nm: load(p) for nm, p in (x.split("=") for x in sys.argv[1:])}
names = list(arms)
for i in range(len(names)):
    for j in range(len(names)):
        if i != j:
            m, n, ag = kl(arms[names[i]], arms[names[j]])
            print(f"KL({names[i]} || {names[j]}) = {m:.5f} over {n} positions, top-1 agreement {100 * ag:.2f}%")
