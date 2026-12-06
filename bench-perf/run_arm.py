#!/usr/bin/env python3
"""Run one benchmark arm of the Qwen4 Q2 262K config and record what it did.

    python3 bench-opt/run_arm.py NAME [--exe PATH] [--arg "--kv-resident 32768"] [--env K=V] [--parallel 2]
                                      [--layer-split 21] [--clients 1,2] [--rounds 3] [--max-tokens 384]

The GPUs are taken through the orchestrator's own lease (POST /admin/gpu/lease): it unloads the production model and
holds its clock cap for the job, so every arm runs at the same clock as production.  This script never touches the
clock itself; it only reads it and fails the arm if the cap was not in place under load.
"""
import argparse, json, os, shlex, signal, statistics, subprocess, sys, threading, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ORQ = "http://127.0.0.1:8080"
BASE = ROOT / "qwen4-q2-262k-int8-x2.json"   # the production config of 05/12 (2 slots + MTP)
PROD_EXE = "/home/andre/strata/wt/strata-qwen4-opt/build-q4lite/strata"   # what production runs
OPT_EXE = str(ROOT / "build-perf" / "strata")


def http(url, body=None, timeout=10):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8", "replace")
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def smi():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,clocks.sm,memory.used,power.draw",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    rows = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        rows.append({"gpu": int(p[0]), "util": float(p[1]), "clock": float(p[2]), "mem": float(p[3]), "power": float(p[4])})
    return rows


def mem_avail_gib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1048576
    return float("nan")


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop = threading.Event()
        self.rows = []
        self.ram = []

    def run(self):
        while not self.stop.is_set():
            self.rows.append(smi())
            self.ram.append(mem_avail_gib())
            self.stop.wait(0.5)

    def summary(self):
        out = {}
        for g in (0, 1):
            v = [r[g] for r in self.rows if len(r) > g]
            if not v:
                continue
            busy = [x for x in v if x["util"] >= 15] or v
            out[f"gpu{g}"] = {"util_med": statistics.median(x["util"] for x in busy),
                              "clock_max": max(x["clock"] for x in v),
                              "mem_max": max(x["mem"] for x in v),
                              "power_med": statistics.median(x["power"] for x in busy)}
        out["ram_avail_min_gib"] = round(min(self.ram), 2) if self.ram else None
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--exe", default="opt", help="'prod', 'opt' or a path")
    ap.add_argument("--arg", action="append", default=[], help="engine args to append (a shell-quoted string)")
    ap.add_argument("--drop", action="append", default=[], help="engine flag to remove together with its value")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--parallel", type=int, default=0)
    ap.add_argument("--layer-split", default=None)
    ap.add_argument("--clients", default="1,2")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--port", type=int, default=18222)
    ap.add_argument("--timing", action="store_true", help="STRATA_DECODE_TIMING=1")
    ap.add_argument("--load-cmd", default=None, help="run this instead of serve_load ({url} is replaced)")
    ap.add_argument("--ready-s", type=int, default=240)
    ap.add_argument("--lease-s", type=int, default=1800)
    ap.add_argument("--nsys", action="store_true", help="trace the measured load with nsys (cuda), report in logs/<name>.nsys-rep")
    ap.add_argument("--nsys-graph", action="store_true", help="with --nsys: graph-level tracing (no per-kernel overhead)")
    a = ap.parse_args()

    cfg = json.loads(BASE.read_text())
    cfg["exe"] = {"prod": PROD_EXE, "opt": OPT_EXE}.get(a.exe, a.exe)
    cfg["cwd"] = str(ROOT)
    cfg["port"] = a.port
    args = list(cfg["args"])
    for d in a.drop:
        if d in args:
            i = args.index(d)
            del args[i:i + 2]
    for s in a.arg:
        args += shlex.split(s)
    cfg["args"] = args
    for kv in a.env:
        k, v = kv.split("=", 1)
        cfg["env"][k] = v
    if a.timing:
        cfg["env"]["STRATA_DECODE_TIMING"] = "1"
    if a.parallel >= 1:   # (1: a single slot, the solo path)
        cfg["parallel"] = a.parallel
    if a.layer_split:
        cfg["layer_split"] = a.layer_split
    for d in ("cfg", "logs", "results"):
        (HERE / d).mkdir(exist_ok=True)
    log = HERE / "logs" / f"{a.name}.log"
    if log.exists():
        log.unlink()
    cfg["log"] = str(log)
    cfgp = HERE / "cfg" / f"{a.name}.json"
    cfgp.write_text(json.dumps(cfg, indent=1))

    result = {"name": a.name, "exe": cfg["exe"], "args": args, "env": cfg["env"], "parallel": a.parallel,
              "layer_split": cfg["layer_split"], "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    lease = http(ORQ + "/admin/gpu/lease", {"holder": f"bench:{a.name}", "max_s": a.lease_s, "wait_s": 3600}, timeout=3660)
    if "lease_id" not in lease:
        print("lease refused:", lease)
        return 2
    srv = None
    url = f"http://127.0.0.1:{a.port}"
    try:
        srv_out = open(HERE / "logs" / f"{a.name}.server.log", "w")
        pre = ["/usr/local/cuda-12.2/bin/nsys", "launch", f"--session-new=perf_{a.name}", "--trace=cuda,nvtx",
               "--trace-fork-before-exec=true", "--cuda-graph-trace=" + ("graph" if a.nsys_graph else "node")] if a.nsys else []
        srv = subprocess.Popen(pre + [sys.executable, "terminal/serve/server.py", "--engine", "strata", "--config", str(cfgp),
                                "--host", "127.0.0.1", "--port", str(a.port), "--no-api-key", "--fit-max-tokens"],
                               cwd=ROOT, stdout=srv_out, stderr=subprocess.STDOUT, start_new_session=True)
        t0 = time.time()
        ok = False
        while time.time() - t0 < a.ready_s and srv.poll() is None:
            try:
                http(url + "/health", timeout=2)
                ok = True
                break
            except Exception:
                time.sleep(1)
        result["load_s"] = round(time.time() - t0, 1)
        if not ok:
            result["error"] = "server not ready"
            print("server not ready; see", log)
            return 3
        # one warm-up request so the first measured round does not pay first-use costs
        subprocess.run([sys.executable, "terminal/tools/serve_load.py", url, "--clients", "1", "--rounds", "1",
                        "--max-tokens", "64", "--model", cfg["model_name"]], cwd=ROOT, capture_output=True, text=True)
        if a.nsys:
            subprocess.run(["/usr/local/cuda-12.2/bin/nsys", "start", f"--session=perf_{a.name}", "--force-overwrite=true", "--sample=none", "--cpuctxsw=none",
                            "-o", str(HERE / "logs" / f"{a.name}")], check=False)
        sm = Sampler()
        sm.start()
        jp = HERE / "results" / f"{a.name}.load.json"
        if a.load_cmd:
            cmd = shlex.split(a.load_cmd.replace("{url}", url))
        else:
            cmd = [sys.executable, "terminal/tools/serve_load.py", url, "--clients", a.clients, "--rounds", str(a.rounds),
                   "--max-tokens", str(a.max_tokens), "--model", cfg["model_name"], "--json", str(jp)]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        sm.stop.set()
        sm.join()
        if a.nsys:
            subprocess.run(["/usr/local/cuda-12.2/bin/nsys", "stop", f"--session=perf_{a.name}"], check=False)
        print(p.stdout[-2500:])
        if p.returncode:
            print(p.stderr[-1500:])
        result["load_stdout"] = p.stdout[-4000:]
        result["load"] = json.loads(jp.read_text()) if jp.exists() and not a.load_cmd else None
        result["gpu"] = sm.summary()
        for ep in ("/metrics", "/v1/status"):
            try:
                result[ep] = http(url + ep, timeout=5)
            except Exception as e:  # noqa: BLE001
                result[ep] = repr(e)
        cap = http(ORQ + "/status")["policy"]["gpu_clock_cap_mhz"]
        worst = max(result["gpu"][g]["clock_max"] for g in ("gpu0", "gpu1") if g in result["gpu"])
        result["clock_ok"] = worst <= cap + 15
        if not result["clock_ok"]:
            print(f"!! clock reached {worst} MHz, above the orchestrator's cap of {cap}: this arm does not count")
    finally:
        if a.nsys:
            subprocess.run(["/usr/local/cuda-12.2/bin/nsys", "shutdown", f"--session=perf_{a.name}"], check=False,
                           capture_output=True)
        if srv is not None and srv.poll() is None:
            os.killpg(srv.pid, signal.SIGTERM)
            try:
                srv.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(srv.pid, signal.SIGKILL)
        try:
            http(ORQ + "/admin/gpu/release", {"lease_id": lease["lease_id"], "reload": False})
        except Exception as e:  # noqa: BLE001
            print("release failed:", e)
        (HERE / "results" / f"{a.name}.json").write_text(json.dumps(result, indent=1, default=str))
    g = result.get("gpu", {})
    print(f"[{a.name}] load {result.get('load_s')}s  clock_ok={result.get('clock_ok')}  "
          + "  ".join(f"{k}: util {v['util_med']:.0f}% clk {v['clock_max']:.0f} mem {v['mem_max']:.0f}MiB {v['power_med']:.0f}W"
                      for k, v in g.items() if k.startswith("gpu"))
          + f"  RAM avail min {g.get('ram_avail_min_gib')} GiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
