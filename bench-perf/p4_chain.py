#!/usr/bin/env python3
"""p4_chain.py TRACE: one group's window chain from a STRATA_P4_TRACE file (L/D per stage, C/P the draft chain):
launch s0 -> s0 done -> launch s1 -> s1 done -> draft launched -> draft landed -> next launch s0, medians in ms."""
import sys, statistics, collections
ev = [l.split() for l in open(sys.argv[1])]
pend = collections.defaultdict(collections.deque)   # stage -> groups in flight (FIFO)
cur = {}                                            # group -> dict of times of its current window
chains = []
for k, a, t, b in ev:
    a, t, b = int(a), float(t) / 1e3, int(b)
    if k == "L":
        pend[a].append(b)
        if a == 0:
            if b in cur and "P" in cur[b]: cur[b]["L0n"] = t; chains.append(cur[b])
            cur[b] = {"L0": t}
        elif b in cur: cur[b]["L1"] = t
    elif k == "D":
        if pend[a]:
            g = pend[a].popleft()
            if g in cur: cur[g]["D%d" % a] = t
    elif k == "C":
        if a in cur: cur[a]["C"] = t
    elif k == "P":
        if a in cur: cur[a]["P"] = t
keys = [("s0 run", "L0", "D0"), ("s0 done -> s1 launch", "D0", "L1"), ("s1 run", "L1", "D1"), ("s1 done -> draft launch", "D1", "C"),
        ("draft chain", "C", "P"), ("draft landed -> next s0", "P", "L0n"), ("whole window", "L0", "L0n")]
ok = [c for c in chains if all(x in c for x in ("L0", "D0", "L1", "D1", "C", "P", "L0n"))]
ok = ok[len(ok) // 10: len(ok) * 9 // 10]
print(f"{len(ok)} windows")
for name, x, y in keys:
    v = sorted(c[y] - c[x] for c in ok)
    print(f"  {name:26s} med {statistics.median(v):6.2f}  p10 {v[len(v)//10]:6.2f}  p90 {v[len(v)*9//10]:6.2f} ms")
