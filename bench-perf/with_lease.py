#!/usr/bin/env python3
"""Run a command while holding the orchestrator's GPU lease (it unloads the production model and keeps its clock cap).
    python3 bench-perf/with_lease.py NAME -- cmd args...
Never touches the clock; prints the max SM clock seen while the command ran."""
import json, subprocess, sys, threading, time, urllib.request
ORQ = "http://127.0.0.1:8080"
def http(path, body=None, timeout=10):
    req = urllib.request.Request(ORQ + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"}, method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())
name, cmd = sys.argv[1], sys.argv[sys.argv.index("--") + 1:]
lease = http("/admin/gpu/lease", {"holder": f"perf:{name}", "max_s": 3600, "wait_s": 900}, timeout=960)
if "lease_id" not in lease:
    sys.exit(f"lease refused: {lease}")
mx = [0, 0]; stop = False
def poll():
    while not stop:
        out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()
        for i, v in enumerate(out[:2]): mx[i] = max(mx[i], int(v))
        time.sleep(0.5)
t = threading.Thread(target=poll, daemon=True); t.start()
try:
    rc = subprocess.run(cmd).returncode
finally:
    stop = True
    http("/admin/gpu/release", {"lease_id": lease["lease_id"], "reload": False})
cap = http("/status")["policy"]["gpu_clock_cap_mhz"]
print(f"[lease {name}] rc={rc} max SM clock {mx} (cap {cap})", file=sys.stderr)
sys.exit(rc)
