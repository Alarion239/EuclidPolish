"""Run the viewer's performance scenarios (scenarios.mjs) against a local stack: the
synthetic bucket (sky_bucket.py) and the cutout server on free ports, with a fresh
cutout cache, then print the results (and the change against an earlier run).

    python perf/run.py                          # phone profile, every scenario
    python perf/run.py --profile desktop --only open,explore
    python perf/run.py --json after.json --baseline before.json
    python perf/run.py --deps DIR               # no access to cdn.jsdelivr.net
    python perf/run.py --cpu 4 --only pan-loading --trace trace.json
    python perf/run.py --only map --net --jsprofile   # the map, with its real sky surveys

Needs Node.js with Playwright and its Chromium (``npm i -g playwright``,
``npx playwright install chromium``). ``--deps DIR``: a folder whose node_modules
holds the page's onnxruntime-web and aladin-lite (``npm install --prefix DIR
onnxruntime-web@1.31.1 aladin-lite@3.8.2``), served in place of the CDN.
Without WebGPU (any machine without a GPU in Chromium) the model runs on the CPU
(``--ep wasm``, the default); on a phone it usually runs on its GPU, so model
times here are a CPU's, and what matters is the page thread (fps, dropped frames,
long tasks) and how soon Euclid shows.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVICE = HERE.parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_http(url: str, proc: subprocess.Popen, timeout: float = 60) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"{proc.args} exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2):
                return
        except OSError:
            time.sleep(0.3)
    raise RuntimeError(f"{url} did not answer in {timeout} s")


def node_env() -> dict:
    """NODE_PATH with the global node_modules, where Playwright usually lives."""
    env = dict(os.environ)
    try:
        npm = subprocess.run(["npm", "root", "-g"], capture_output=True, text=True, timeout=30)
        root = npm.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        root = ""
    if root:
        env["NODE_PATH"] = os.pathsep.join(p for p in (env.get("NODE_PATH"), root) if p)
    return env


def start_stack(workdir: Path, latency_ms: float, workers: int) -> tuple[str, list[subprocess.Popen]]:
    """The bucket and the cutout server, logging into workdir; returns the viewer URL."""
    bucket_port, server_port = free_port(), free_port()
    procs = []
    bucket = subprocess.Popen([sys.executable, str(HERE / "sky_bucket.py"), "--port", str(bucket_port),
                               "--latency-ms", str(latency_ms)],
                              stdout=open(workdir / "bucket.log", "w"), stderr=subprocess.STDOUT)
    procs.append(bucket)
    wait_http(f"http://127.0.0.1:{bucket_port}/?prefix=q1/MER/x/VIS", bucket)
    env = dict(os.environ, PORT=str(server_port), EUCLID_BUCKET_URL=f"http://127.0.0.1:{bucket_port}",
               SR_CACHE="off", WORKERS=str(workers), CUTOUT_CACHE_DIR=str(workdir / "cutouts"))
    server = subprocess.Popen([sys.executable, str(SERVICE / "cutout_server.py")], cwd=SERVICE, env=env,
                              stdout=open(workdir / "server.log", "w"), stderr=subprocess.STDOUT)
    procs.append(server)
    wait_http(f"http://127.0.0.1:{server_port}/health", server)
    return f"http://127.0.0.1:{server_port}/", procs


def run_scenarios(url: str, args: argparse.Namespace, out: Path) -> dict:
    cmd = ["node", str(HERE / "scenarios.mjs"), "--url", url, "--profile", args.profile, "--ep", args.ep,
           "--cpu", str(args.cpu), "--timeout", str(args.timeout), "--json", str(out)]
    if args.only:
        cmd += ["--only", args.only]
    if args.deps:
        cmd += ["--deps", str(Path(args.deps).resolve())]
    if args.trace:
        cmd += ["--trace", str(Path(args.trace).resolve())]
    cmd += ["--net"] if args.net else []
    cmd += ["--jsprofile"] if args.jsprofile else []
    subprocess.run(cmd, check=True, env=node_env())
    return json.loads(out.read_text())


def table(result: dict, baseline: dict | None) -> str:
    rows = [("scenario", "metric", "now") + (("before", "change") if baseline else ())]
    for name, metrics in result["scenarios"].items():
        before = (baseline or {}).get("scenarios", {}).get(name, {})
        for key, value in metrics.items():
            if isinstance(value, (dict, list)):
                value = json.dumps(value)
            row = (name, key, str(value))
            if baseline:
                old = before.get(key)
                change = ""
                if isinstance(value, (int, float)) and isinstance(old, (int, float)) and old:
                    change = f"{100 * (value - old) / old:+.0f}%"
                row += ("" if old is None else str(old), change)
            rows.append(row)
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip() for r in rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--profile", default="phone", choices=["phone", "desktop"])
    ap.add_argument("--ep", default="wasm", choices=["wasm", "auto"],
                    help="the model on the CPU, or the page's choice")
    ap.add_argument("--cpu", type=float, default=1, help="CPU slowdown (DevTools throttling), e.g. 4")
    ap.add_argument("--only", help="open, pan-loading, pan-settled, pinch, explore, map (comma-separated)")
    ap.add_argument("--deps", help="node_modules folder to serve the page's CDN libraries from")
    ap.add_argument("--url", help="an already running viewer instead of a local stack")
    ap.add_argument("--latency-ms", type=float, default=25, help="the bucket's latency per request")
    ap.add_argument("--workers", type=int, default=2, help="cutout server processes")
    ap.add_argument("--timeout", type=int, default=240, help="seconds to wait for blocks per step")
    ap.add_argument("--json", help="write the results here")
    ap.add_argument("--trace", help="a Chrome trace of the first scenario (chrome://tracing, Perfetto)")
    ap.add_argument("--net", action="store_true", help="let the page reach the map's surveys")
    ap.add_argument("--jsprofile", action="store_true", help="page JavaScript time by function")
    ap.add_argument("--baseline", help="an earlier --json to compare against")
    args = ap.parse_args()
    if shutil.which("node") is None:
        print("needs Node.js (and Playwright)", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory(prefix="polish-perf-") as tmp:
        work = Path(tmp)
        procs = []
        try:
            url = args.url
            if not url:
                url, procs = start_stack(work, args.latency_ms, args.workers)
            result = run_scenarios(url, args, Path(args.json) if args.json else work / "result.json")
        finally:
            for p in procs:
                p.terminate()
            for p in procs:
                try:
                    p.wait(10)
                except subprocess.TimeoutExpired:
                    p.kill()
    baseline = json.loads(Path(args.baseline).read_text()) if args.baseline else None
    print()
    print(f"profile {result['profile']}, model on {result['ep']}, CPU slowdown ×{result['cpu_throttle']}")
    print(table(result, baseline))
    return 1 if any("error" in m for m in result["scenarios"].values()) else 0


if __name__ == "__main__":
    sys.exit(main())
