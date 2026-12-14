"""Planifica y ejecuta secuencialmente los experimentos CPU del MAPPO propio."""
import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "configs" / "propio_experiments.yaml"


def benchmark_summary(run_dir, elapsed):
    metadata = json.loads((run_dir / "metadata.json").read_text())
    with (run_dir / "metrics.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    steps = int(rows[-1]["env_steps"])
    total = sum(float(row["sec"]) for row in rows)
    collect = sum(float(row["sec_collect"]) for row in rows)
    update = sum(float(row["sec_update"]) for row in rows)
    print(f"{run_dir.name} | {steps} pasos | init={metadata['sec_init']:.2f}s "
          f"collect={collect:.2f}s update={update:.2f}s train={total:.2f}s "
          f"wall={elapsed:.2f}s | {steps / total:.1f} pasos/s", flush=True)


def main():
    matrix = yaml.safe_load(MATRIX.read_text())
    budgets = matrix["anneal_by_budget"]
    bench = matrix["benchmark"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("benchmark", "train"))
    parser.add_argument("--teams", type=int, nargs="+", choices=matrix["team_sizes"])
    parser.add_argument("--seeds", type=int, nargs="+", choices=matrix["seeds"])
    parser.add_argument("--budget", type=int, choices=budgets, default=600)
    parser.add_argument("--benchmark-iterations", type=int, choices=range(10, 21), default=bench["iterations"])
    parser.add_argument("--results-root", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--time-limit-minutes", type=float, help="límite para iniciar otro run")
    parser.add_argument("--resume", action="store_true", help="reanuda runs existentes y omite los completos")
    launch = parser.add_mutually_exclusive_group()
    launch.add_argument("--dry-run", action="store_true")
    launch.add_argument("--execute", action="store_true", help="ejecuta el plan de entrenamiento definitivo")
    args = parser.parse_args()
    if args.threads < 1 or (args.time_limit_minutes is not None and args.time_limit_minutes <= 0):
        parser.error("los hilos y el límite de tiempo deben ser positivos")
    benchmark = args.mode == "benchmark"
    if benchmark and args.seeds is not None:
        parser.error(f"los benchmarks usan la semilla {bench['seed']}")
    root = args.results_root or (ROOT / "runs" / "benchmarks" if benchmark else ROOT / "runs")
    root = root.resolve()
    teams = dict.fromkeys(args.teams or matrix["team_sizes"])
    seeds = [bench["seed"]] if benchmark else dict.fromkeys(args.seeds or matrix["seeds"])
    iterations = args.benchmark_iterations if benchmark else args.budget
    dry_run = args.dry_run or (not benchmark and not args.execute)
    runtime_env = {
        "OMP_NUM_THREADS": str(args.threads), "MKL_NUM_THREADS": str(args.threads),
        "OPENBLAS_NUM_THREADS": str(args.threads), "PYTHONHASHSEED": "0",
    }
    base = MATRIX.with_name(matrix["base_config"])
    deadline = None if args.time_limit_minutes is None else time.monotonic() + 60 * args.time_limit_minutes

    for n in teams:
        for seed in seeds:
            if not dry_run and deadline is not None and time.monotonic() >= deadline:
                print("Límite de tiempo alcanzado. Los runs pendientes quedan para otra invocación.")
                return 0
            prefix = "bench_propio" if benchmark else "propio"
            name = f"{prefix}_{n}v{n}_s{seed}"
            run_dir = root / name
            cmd = [
                sys.executable, str(ROOT / "scripts" / "train.py"), "--config", str(base),
                "--run-name", name, "--results-root", str(root), "--target-iterations", str(iterations),
            ]
            if args.resume and run_dir.exists():
                cmd.append("--resume")
            cmd.extend(["--set", f"seed={seed}", f"env.n_per_team={n}", f"iterations={iterations}",
                        f"anneal_epochs={budgets[args.budget]}"])
            print(shlex.join([*(f"{k}={v}" for k, v in runtime_env.items()), *cmd]), flush=True)
            if dry_run:
                continue
            started = time.perf_counter()
            result = subprocess.run(cmd, env={**os.environ, **runtime_env}, check=False)
            if result.returncode:
                return result.returncode
            if benchmark:
                benchmark_summary(run_dir, time.perf_counter() - started)
    return 0


if __name__ == "__main__":
    sys.exit(main())
