"""Ejecutar o reanudar la matriz emparejada en bloques por mapa y equipo."""
import argparse
import csv
import fcntl
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from functools import lru_cache
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import torch
from evaluate import MAPS, ROOT, CTFParallelEnv, env_options, make_policy, metadata, paired_games
from _evaluation_files import blocks, digest, read_block, read_plan, schedule, validate
from ctf.checkpoint import _atomic_path, _write_json


def build_plan(args):
    maps = {k: dict(MAPS[k]) for k in args.maps}
    for cfg in maps.values():
        if args.uniform_horizon:
            cfg["max_steps"] = 150
    files = {}
    for n in args.teams:
        for seed in args.seeds:
            for alg in ("propio", "rllib"):
                run = f"{alg}_{n}v{n}_s{seed}"
                base = args.runs_root / run
                for rel in ("config.json", "ckpt/epoch_000600.pt"):
                    files[f"{run}/{rel}"] = digest(base / rel)
                spec = ("rllib:" if alg == "rllib" else "") + run + ":600"
                policy, _, cfg = make_policy(spec, root=args.runs_root)
                if (cfg["seed"] != seed or cfg["env"]["size"] != 10 or cfg["env"]["n_per_team"] != n
                        or cfg["env"]["view_radius"] != 3 or policy.bundle["steps"] != 1228800):
                    raise ValueError(f"Checkpoint definitivo incompatible en {run}")
    sources = ["scripts/evaluate.py", "scripts/_load.py", "src/ctf/env.py", "src/ctf/maps.py",
               "src/ctf/paths.py", "src/ctf/mappo/heuristic.py", "src/ctf/mappo/opponents.py",
               "src/ctf/mappo/networks.py"]
    episodes = {k: args.episodes or (200 if k == "M1" else 100) for k in maps}
    return dict(experiment=args.output.name, teams=args.teams, seeds=args.seeds, maps=maps,
                seed=args.seed, episodes=episodes, files=files,
                sources={k: digest(ROOT / k) for k in sources}, version=1)


def recover(path, plan, name, n):
    if not path.exists():
        return []
    # El formato de este experimento no contiene saltos de línea dentro de campos.
    data = path.read_bytes()
    lines = data[:data.rfind(b"\n")+1].decode().splitlines()
    rows = list(csv.DictReader(lines))
    if len(rows) % 2:
        rows.pop()
    validate(rows, plan, name, n, partial=True)
    if len(lines) != len(rows) + 1 or not data.endswith(b"\n"):
        with _atomic_path(path) as tmp:
            tmp.write_text("".join(line + "\n" for line in lines[:len(rows)+1]))
    return rows


@lru_cache(maxsize=24)
def player(spec, root):
    if spec not in ("random", "heuristic"):
        spec += ":600"
    return make_policy(spec, root=root)


def execute_block(task):
    path, name, n, plan, root, stop = task
    if stop.exists():
        return False
    if path.exists():
        rows = read_block(path, plan, name, n)
        print(f"Verificado {path} ({len(rows)} partidas)", flush=True)
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".partial")
    rows = recover(part, plan, name, n)
    jobs = list(schedule(plan, name, n))
    offset = len(rows) // 2
    print(f"Inicio {path} · {offset}/{len(jobs)} parejas", flush=True)
    writer = None
    previous = None
    with part.open("a", newline="") as file:
        for i, (sa, sb, match, seed) in enumerate(jobs[offset:], offset + 1):
            if stop.exists():
                return False
            if previous != match:
                a, na, ca = player(sa, root)
                b, nb, cb = player(sb, root) if sa != sb else make_policy(sb, root=root)
                cfg = env_options((ca, cb), dict(plan["maps"][name], n_per_team=n))
                header = dict(experiment=plan["experiment"], map_id=name, mode="greedy",
                              **metadata(a, na, "a"), **metadata(b, nb, "b"))
                previous = match
            with closing(CTFParallelEnv(**cfg)) as env:
                pair = list(paired_games(env, a, b, seed, 1, match, record_actions=True))
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=[*header, *pair[0]])
                if not file.tell():
                    writer.writeheader()
            writer.writerows({**header, **row} for row in pair)
            file.flush()
            if i % 100 == 0:
                print(f"{path} · {i}/{len(jobs)} parejas", flush=True)
    read_block(part, plan, name, n)
    part.replace(path)
    print(f"Completado {path}", flush=True)
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("runs/evaluation_final"))
    p.add_argument("--runs-root", type=Path, default=Path("runs"))
    p.add_argument("--teams", type=int, nargs="+", choices=(2, 3, 4), default=[2, 3, 4])
    p.add_argument("--seeds", type=int, nargs="+", choices=(0, 1, 2), default=[0, 1, 2])
    p.add_argument("--maps", nargs="+", choices=MAPS, default=["M1", "M2", "M3"] +
                   [k for k in MAPS if k not in ("M1", "M2", "M3")])
    p.add_argument("--workers", type=int, choices=(1, 2), default=2)
    p.add_argument("--episodes", type=int, help="partidas por cruce para pruebas cortas")
    p.add_argument("--uniform-horizon", action="store_true", help="150 pasos en todos los escenarios")
    p.add_argument("--seed", type=int, default=51_000_000)
    p.add_argument("--execute", action="store_true", help="sin este flag solo se verifica el plan")
    args = p.parse_args()
    if args.episodes is not None and (args.episodes < 2 or args.episodes % 2):
        p.error("se requiere una cantidad positiva y par de partidas")
    if args.seed < 50_000_000 or any(len(v) != len(set(v)) for v in (args.teams, args.maps, args.seeds)):
        p.error("usa semillas de test >= 50000000 y listas sin duplicados")
    torch.set_num_threads(1)
    plan = build_plan(args)
    root = args.output
    jobs = list(blocks(root, plan))
    count = sum(plan["episodes"].values()) * len(args.teams) * (5 * len(args.seeds) + 2)
    print(f"{len(jobs)} bloques · {count} partidas · {args.workers} procesos", flush=True)
    if not args.execute:
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = root / "experiment_config.json"
        if manifest.exists():
            if read_plan(root) != plan:
                p.error("cambió el protocolo, código o checkpoint. Usa otro directorio")
        elif any(path.exists() or path.with_suffix(".partial").exists() for path, _, _ in jobs):
            p.error("hay resultados sin manifiesto en el directorio")
        else:
            _write_json(manifest, plan)
        stop = root / "STOP"
        tasks = [(path, name, n, plan, args.runs_root, stop) for path, name, n in jobs]
        if args.workers == 1:
            completed = all(map(execute_block, tasks))
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(execute_block, task) for task in tasks]
                try:
                    completed = all(f.result() for f in as_completed(futures))
                except BaseException:
                    stop.touch()
                    for future in futures:
                        future.cancel()
                    raise
        if not completed or stop.exists():
            raise SystemExit(75)
        from summarize_evaluation import summarize
        summarize(root)


if __name__ == "__main__":
    main()
