"""Which kernels of the verify window grow with T: nsys sqlite exports of fixed-window runs side by side.

usage: prof_diff.py T2.sqlite:2 T4.sqlite:4 ... [--top 25]
Per GPU: the graph kind (kernel count) with the most time is taken as the verify window; per kernel name, the mean
us per window; the slope per row (least squares over T) and the share of the window's growth.
"""
import argparse, collections, sqlite3, statistics, sys


def load(db):
    c = sqlite3.connect(db)
    names = dict(c.execute("select id, value from StringIds"))
    rows = c.execute("select deviceId, correlationId, start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
    groups = collections.defaultdict(list)
    for d, cid, s, e, n in rows:
        groups[(d, cid)].append((s, e, names[n]))
    out = {}
    for dev in sorted({r[0] for r in rows}):
        kinds = collections.defaultdict(list)
        for (d, cid), g in groups.items():
            if d == dev and len(g) > 3:
                kinds[len(g)].append(g)
        summary = []
        for nk, v in sorted(kinds.items(), key=lambda x: -sum(sum(k[1] - k[0] for k in g) for g in x[1])):
            tot = sum(sum(k[1] - k[0] for k in g) for g in v)
            span = statistics.median(max(k[1] for k in g) - min(k[0] for k in g) for g in v) / 1e3
            summary.append((nk, len(v), tot / 1e6, span))
        # the verify window: the kinds whose launches are many and long; take the top kind by total time
        nk, v = max(kinds.items(), key=lambda x: sum(sum(k[1] - k[0] for k in g) for g in x[1]))
        per = collections.defaultdict(float)
        cnt = collections.defaultdict(float)
        for g in v:
            for s, e, n in g:
                per[n] += (e - s) / 1e3
                cnt[n] += 1
        W = len(v)
        out[dev] = {"kind": nk, "windows": W, "span": statistics.median(max(k[1] for k in g) - min(k[0] for k in g) for g in v) / 1e3,
                    "ksum": statistics.median(sum(k[1] - k[0] for k in g) for g in v) / 1e3,
                    "per": {n: t / W for n, t in per.items()}, "cnt": {n: c / W for n, c in cnt.items()}, "kinds": summary[:6]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    runs = []
    for r in a.runs:
        db, T = r.rsplit(":", 1)
        runs.append((int(T), load(db)))
    runs.sort()
    Ts = [T for T, _ in runs]
    devs = sorted(set().union(*[set(d) for _, d in runs]))
    for dev in devs:
        print(f"\n===== GPU{dev}")
        for T, d in runs:
            if dev in d:
                x = d[dev]
                print(f"T{T}: verify graph of {x['kind']} kernels x{x['windows']}, span {x['span']:.0f} us, kernels {x['ksum']:.0f} us; "
                      f"kinds (n, launches, ms, span us): {[(k, n, round(ms), round(sp)) for k, n, ms, sp in x['kinds']]}")
        names = set().union(*[set(d[dev]["per"]) for _, d in runs if dev in d])
        rows = []
        for n in names:
            ys = [d[dev]["per"].get(n, 0.0) if dev in d else 0.0 for _, d in runs]
            mx = sum(Ts) / len(Ts); my = sum(ys) / len(ys)
            den = sum((t - mx) ** 2 for t in Ts) or 1
            b = sum((t - mx) * (y - my) for t, y in zip(Ts, ys)) / den
            cnts = [round(d[dev]["cnt"].get(n, 0.0), 1) if dev in d else 0 for _, d in runs]
            rows.append((b, ys, cnts, n))
        tot_b = sum(r[0] for r in rows)
        print(f"   window growth: {tot_b:.0f} us per row (sum of kernel slopes)")
        print("   " + "  ".join(f"{'T' + str(t):>7s}" for t in Ts) + "   us/row  share  calls/window  kernel")
        for b, ys, cnts, n in sorted(rows, key=lambda r: -r[0])[:a.top]:
            print("   " + "  ".join(f"{y:7.0f}" for y in ys) + f"  {b:7.0f}  {100 * b / max(tot_b, 1e-9):4.0f}%  {cnts}  {n[:70]}")
        big = sorted(rows, key=lambda r: -r[1][0])[:8]
        print("   largest at T%d: " % Ts[0] + "; ".join(f"{n[:40]} {ys[0]:.0f}" for b, ys, c, n in big))


if __name__ == "__main__":
    main()
