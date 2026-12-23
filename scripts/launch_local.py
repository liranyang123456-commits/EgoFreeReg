"""Run a sharded script as several low-priority processes on the local machine and wait for them.

    python scripts/launch_local.py --procs 8 --log_dir outputs/benchmark_suite -- \
        scripts/run_benchmark_suite.py --sequences outputs/sequences/benchmark.npz --out_dir outputs/benchmark_suite

Process i is started with the additional argument `--shard i/<procs>`; its output goes to
<log_dir>/run.shard<i>.log. Every process uses one thread (PyTorch, OpenCV, BLAS) and the CPU for all stages.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--procs", type=int, default=8)
    parser.add_argument("--log_dir", type=str, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- script.py [args...]")
    args = parser.parse_args()
    command = [c for c in args.command if c != "--"] if args.command[:1] == ["--"] else args.command
    log_dir = ROOT / args.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env.setdefault("EGOFREEREG_DEVICE", "cpu")
    for var in ("EGOFREEREG_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[var] = str(args.threads)
    flags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)          # Windows only
    procs = []
    for i in range(args.procs):
        cmd = [sys.executable, "-u", *command]
        if args.procs > 1:
            cmd += ["--shard", f"{i}/{args.procs}"]
        log = (log_dir / f"run.shard{i}.log").open("w", encoding="utf-8")
        procs.append((subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=flags), log))
    codes = []
    for proc, log in procs:
        codes.append(proc.wait())
        log.close()
    print(f"[launch_local] exit codes: {codes}", flush=True)
    sys.exit(max(codes) if codes else 0)


if __name__ == "__main__":
    main()
