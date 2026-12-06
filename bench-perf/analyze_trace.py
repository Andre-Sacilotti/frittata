#!/usr/bin/env python3
"""Where a decode cycle's time goes, from an nsys export (sqlite) of run_arm.py --nsys.

    python3 bench-perf/analyze_trace.py bench-perf/logs/NAME.sqlite [--top 16] [--timeline 60]

Kernels are grouped by (GPU, correlationId): every kernel of one cudaGraphLaunch shares it, so a group is one graph
launch (a decode window, a commit, a draft step).  For each GPU the report gives the busy share, the graph kinds
by kernel count with their median span, the top kernels per launch of the largest kind, and a timeline.
"""
import argparse, collections, sqlite3, statistics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--top", type=int, default=16)
    ap.add_argument("--timeline", type=float, default=45.0, help="ms of timeline to print (0: none)")
    a = ap.parse_args()
    c = sqlite3.connect(a.db)
    names = dict(c.execute("select id, value from StringIds"))
    rows = c.execute("select deviceId, correlationId, start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL "
                     "order by start").fetchall()
    groups = collections.defaultdict(list)
    for d, cid, s, e, n in rows:
        groups[(d, cid)].append((s, e, names[n]))
    devs = sorted({r[0] for r in rows})
    t_lo = min(r[2] for r in rows)
    t_hi = max(r[3] for r in rows)
    for dev in devs:
        ks = sorted((r[2], r[3]) for r in rows if r[0] == dev)
        busy, last = 0, 0
        for s, e in ks:
            if e > last:
                busy += e - max(s, last)
                last = e
        print(f"GPU{dev}: busy {busy / 1e6:.0f} of {(t_hi - t_lo) / 1e6:.0f} ms ({100 * busy / (t_hi - t_lo):.0f}%)")
        kinds = collections.defaultdict(list)
        for (d, cid), g in groups.items():
            if d == dev and len(g) > 3:
                kinds[len(g)].append(g)
        tot = sum(sum(k[1] - k[0] for k in g) for v in kinds.values() for g in v)
        for nk, v in sorted(kinds.items(), key=lambda x: -sum(sum(k[1] - k[0] for k in g) for g in x[1]))[:6]:
            span = statistics.median(max(k[1] for k in g) - min(k[0] for k in g) for g in v) / 1e3
            ksum = statistics.median(sum(k[1] - k[0] for k in g) for g in v) / 1e3
            print(f"   graph of {nk:4d} kernels x{len(v):5d}: span {span:8.1f} us, kernels {ksum:8.1f} us "
                  f"({100 * sum(sum(k[1] - k[0] for k in g) for g in v) / max(tot, 1):.0f}% of the GPU's graph time)")
        if kinds:
            nk, v = max(kinds.items(), key=lambda x: len(x[1]) * len(x[0:1]) * x[0])
            agg = collections.defaultdict(lambda: [0, 0])
            for g in v:
                for s, e, n in g:
                    agg[n][0] += e - s
                    agg[n][1] += 1
            W = len(v)
            print(f"   top kernels of the {nk}-kernel graph, per launch:")
            for n, (t, cnt) in sorted(agg.items(), key=lambda x: -x[1][0])[:a.top]:
                print(f"      {t / W / 1e3:8.1f} us  x{cnt / W:5.1f}  {n[:64]}")
    if a.timeline > 0:
        launches = sorted(((min(k[0] for k in g), max(k[1] for k in g), d, len(g)) for (d, cid), g in groups.items()
                           if len(g) > 3), key=lambda x: x[0])
        mid = launches[len(launches) // 2][0]
        print(f"\ntimeline from the middle of the trace ({a.timeline} ms):")
        for s, e, d, n in launches:
            if mid <= s <= mid + a.timeline * 1e6:
                print(f"   {'      ' * d}GPU{d} n={n:4d}  {(s - mid) / 1e6:7.2f} - {(e - mid) / 1e6:7.2f}")


if __name__ == "__main__":
    main()


def gaps(db, top=12):
    """Idle time between consecutive graph launches on each GPU, summed by (previous kind -> next kind)."""
    c = sqlite3.connect(db)
    rows = c.execute("select deviceId, correlationId, start, end from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
    groups = collections.defaultdict(list)
    for d, cid, s, e in rows:
        groups[(d, cid)].append((s, e))
    for dev in sorted({r[0] for r in rows}):
        ls = sorted((min(s for s, _ in g), max(e for _, e in g), len(g)) for (d, _), g in groups.items() if d == dev)
        span = ls[-1][1] - ls[0][0]
        agg = collections.defaultdict(lambda: [0, 0])
        busy = 0
        for (s0, e0, n0), (s1, e1, n1) in zip(ls, ls[1:]):
            busy += e0 - s0
            gap = s1 - e0
            if gap > 0:
                k = (n0 if n0 > 3 else 1, n1 if n1 > 3 else 1)
                agg[k][0] += gap
                agg[k][1] += 1
        tot = sum(v[0] for v in agg.values())
        print(f"GPU{dev}: launches {len(ls)}, idle between launches {tot / 1e6:.0f} of {span / 1e6:.0f} ms")
        for (a, b), (t, n) in sorted(agg.items(), key=lambda x: -x[1][0])[:top]:
            print(f"   {a:5d} -> {b:5d}: {t / 1e6:8.1f} ms in {n:6d} gaps, median-ish {t / max(n, 1) / 1e3:7.1f} us")


if __name__ == "__main__" and False:
    pass
