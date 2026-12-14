"""Planifica benchmarks CPU, calibración 2v2 y entrenamientos RLlib secuenciales."""
import argparse
import csv
import itertools
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
MATRIX = yaml.safe_load((CONFIGS / "rllib_experiments.yaml").read_text())
COMMON = yaml.safe_load((CONFIGS / "propio_experiments.yaml").read_text())
CAL = MATRIX["calibration"]
VARIANTS = MATRIX["variants"]
STEPS = 2048


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("benchmark", "calibrate", "train"))
    parser.add_argument("--teams", type=int, nargs="+", choices=COMMON["team_sizes"])
    parser.add_argument("--seeds", type=int, nargs="+", choices=COMMON["seeds"])
    parser.add_argument("--runners", type=int, nargs="+", choices=(0, 2, 4), default=[0])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--budget", type=int, choices=COMMON["anneal_by_budget"], default=600)
    parser.add_argument("--calibration-iterations", type=int, help="bloques por piloto")
    parser.add_argument("--anneal-epochs", type=int, help="bloques hasta beta cero en calibración")
    parser.add_argument("--eval-every", type=int, help="evaluar los checkpoints cada N bloques al final")
    parser.add_argument("--benchmark-iterations", type=int, choices=range(10, 21),
                        default=COMMON["benchmark"]["iterations"])
    parser.add_argument("--results-root", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="dos bloques de 32 pasos y una pareja por rival")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--variants", nargs="+", choices=VARIANTS)
    variant.add_argument("--selection", type=Path, help="selection.json generado por la calibración")
    launch = parser.add_mutually_exclusive_group()
    launch.add_argument("--dry-run", action="store_true")
    launch.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    custom = [v for v in (args.calibration_iterations, args.anneal_epochs, args.eval_every)
              if v is not None]
    if custom:
        if args.mode != "calibrate" or args.smoke or min(custom) < 1:
            parser.error("los ajustes de calibración requieren calibrate sin --smoke y valores positivos")
        if not args.results_root or args.results_root.resolve() == ROOT / "runs/calibration":
            parser.error("usa --results-root con una carpeta aparte para proteger la calibración original")
        if args.eval_every:
            base = yaml.safe_load((CONFIGS / MATRIX["base_config"]).read_text())
            if args.eval_every % base["save_every"]:
                parser.error(f"--eval-every debe ser múltiplo de {base['save_every']}")
    if args.threads < 1:
        parser.error("--threads debe ser positivo")
    if args.mode != "train" and (args.seeds or args.selection):
        parser.error("benchmark y calibración usan semilla 42. --selection solo se usa en train")
    if args.mode == "calibrate" and args.teams and args.teams != [2]:
        parser.error("la calibración usa exclusivamente 2v2")
    if args.mode != "benchmark" and len(args.runners) > 1:
        parser.error("elige una única cantidad de runners fuera del benchmark")
    if args.mode == "train" and (args.smoke or len(args.variants or []) > 1):
        parser.error("train usa una sola configuración sin --smoke")
    if args.selection:
        selected = json.loads(args.selection.read_text())
        label = selected["variant"]
        if label not in VARIANTS or selected["params"] != VARIANTS[label] or selected["smoke"]:
            parser.error("selección incompatible o procedente de un smoke")
        args.variants = [label]
        if not selected["results"][label]["random_ok"]:
            print("Aviso: ninguna variante superó el 50 % de victorias contra Random por ambos lados.",
                  file=sys.stderr)
    args.variants = sorted(set(args.variants or ["A"]))
    folder = {"benchmark": "benchmarks", "calibrate": "calibration", "train": ""}[args.mode]
    args.root = (args.results_root or ROOT / "runs" / folder).resolve()
    if args.smoke:
        args.root /= "smoke"
    return args


def jobs(args):
    calibration = args.mode == "calibrate"
    teams = [CAL["n_per_team"]] if calibration else args.teams or COMMON["team_sizes"]
    seeds = (args.seeds or COMMON["seeds"]) if args.mode == "train" else [CAL["seed"]]
    iterations = {"benchmark": args.benchmark_iterations, "train": args.budget,
                  "calibrate": getattr(args, "calibration_iterations", None) or CAL["iterations"]}[args.mode]
    anneal = ((getattr(args, "anneal_epochs", None) or CAL["anneal_epochs"])
              if calibration else COMMON["anneal_by_budget"][args.budget])
    batch = 32 if args.smoke else STEPS
    if args.smoke:
        iterations = 2
    for variant, workers, n, seed in itertools.product(args.variants, dict.fromkeys(args.runners),
                                                      dict.fromkeys(teams), dict.fromkeys(seeds)):
        prefix = {"benchmark": f"bench_rllib_{variant}_r{workers}",
                  "calibrate": f"cal_rllib_{variant}_r{workers}", "train": "rllib"}[args.mode]
        name = f"{prefix}_{n}v{n}_s{seed}"
        path = args.root / name
        cmd = [sys.executable, str(ROOT / "scripts/train_rllib.py"),
               "--config", str(CONFIGS / MATRIX["base_config"]), "--run-name", name,
               "--results-root", str(args.root), "--target-iterations", str(iterations)]
        if args.resume and path.exists():
            cmd.append("--resume")
        overrides = {"seed": seed, "env.n_per_team": n, "batch_size": batch,
                     "runners": workers, "anneal_steps": anneal * STEPS, **VARIANTS[variant]}
        cmd += ["--set", *(f"{k}={v}" for k, v in overrides.items())]
        yield variant, path, cmd, iterations * batch


def verify_run(path, target, wall):
    with (path / "metrics.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    if int(rows[-1]["env_steps"]) != target:
        raise ValueError(f"{path.name}: presupuesto distinto de {target} pasos")
    total = sum(float(r["sec"]) for r in rows)
    metadata = json.loads((path / "metadata.json").read_text())
    return dict(run=path.name, env_steps=target, sec_init=metadata["sec_init"],
                sec_collect=sum(float(r["sec_collect"]) for r in rows),
                sec_update=sum(float(r["sec_update"]) for r in rows),
                sec_train=total, env_steps_per_sec=target / total, wall_this_call=wall)


def evaluation_epochs(args):
    last = args.calibration_iterations or CAL["iterations"]
    return [*range(args.eval_every, last, args.eval_every), last]


def validate(args, runs):
    sys.path.insert(0, str(ROOT / "src"))
    import torch
    from ctf.mappo_rllib.calibration import evaluate, ranking

    torch.set_num_threads(args.threads)
    pairs = 1 if args.smoke else CAL["pairs_per_opponent"]
    if args.eval_every:
        from ctf.checkpoint import _atomic_path

        history = []
        scores = {}
        for label, path in runs.items():
            for epoch in evaluation_epochs(args):
                score = evaluate(path, pairs, CAL["validation_seed"], epoch=epoch)
                scores[label] = score  # Solo la última iteración decide la selección.
                history.append(dict(variant=label, epoch=epoch, env_steps=epoch * STEPS, **score))
                print(f"{label} bloque {epoch} · victorias de MAPPO contra Random "
                      f"azul {score['wins_random_blue']:.0%}, rojo {score['wins_random_red']:.0%} "
                      f"· contra heurístico azul {score['wins_heuristic_blue']:.0%}, "
                      f"rojo {score['wins_heuristic_red']:.0%}", flush=True)
                with _atomic_path(args.root / "validation_history.csv") as tmp, tmp.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=history[0])
                    writer.writeheader()
                    writer.writerows(history)
    else:
        scores = {label: evaluate(path, pairs, CAL["validation_seed"]) for label, path in runs.items()}
    best = max(scores, key=lambda label: ranking(scores[label]))
    report = dict(variant=best, params=VARIANTS[best], results=scores, smoke=args.smoke,
                  seed=CAL["seed"], pairs=pairs, runs={k: v.name for k, v in runs.items()})
    if args.eval_every:
        report.update(epochs=evaluation_epochs(args), runners=args.runners[0],
                      anneal_epochs=args.anneal_epochs or CAL["anneal_epochs"])
        if not scores[best]["random_ok"]:
            report.update(variant=None, params=None)
    output = args.root / "selection.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), output)
    if args.smoke:
        print("Smoke de integración. No usar para elegir hiperparámetros.")
    elif not scores[best]["random_ok"]:
        print("Ninguna variante supera el 50 % de victorias vs Random por ambos lados.")


def main():
    args = parse_args()
    runtime = dict(OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                   OPENBLAS_NUM_THREADS=str(args.threads), PYTHONHASHSEED="0")
    runs, summaries = {}, []
    for label, path, cmd, target in jobs(args):
        print(shlex.join([*(f"{k}={v}" for k, v in runtime.items()), *cmd]), flush=True)
        if not args.execute:
            continue
        start = time.perf_counter()
        subprocess.run(cmd, env={**os.environ, **runtime}, check=True)
        summary = verify_run(path, target, time.perf_counter() - start)
        print(json.dumps(summary), flush=True)
        summaries.append(summary)
        runs[label] = path
    if args.mode == "calibrate":
        if args.execute:
            validate(args, runs)
        else:
            print("Validación emparejada vs Random y heurístico. Salida en", args.root)
            if args.eval_every:
                print("Checkpoints de validación:", evaluation_epochs(args))
    if args.mode == "benchmark" and args.execute:
        with (args.root / "benchmark_rllib.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=summaries[0])
            writer.writeheader()
            writer.writerows(summaries)


if __name__ == "__main__":
    main()
