"""Entrena MAPPO.  docker compose run --rm ctf python scripts/train.py --config configs/mappo_v2_rules.yaml"""
import argparse
import fcntl
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import yaml  # noqa: E402

from ctf.mappo.trainer import MAPPOTrainer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/mappo_v2_rules.yaml")
ap.add_argument("--resume", action="store_true", help="continúa desde el último checkpoint")
ap.add_argument("--run-name", help="sobrescribe run_name de la config")
ap.add_argument("--results-root", type=Path, default=Path("runs"))
budget = ap.add_mutually_exclusive_group()
budget.add_argument("--iterations", type=int, help="iteraciones adicionales")
budget.add_argument("--target-iterations", type=int, help="iteración total que debe alcanzar este run")
ap.add_argument("--set", nargs="*", default=[], help="overrides clave=valor, p.ej. beta0=0 env.n_per_team=2")
a = ap.parse_args()

cfg = yaml.safe_load(Path(a.config).read_text())
if a.run_name:
    cfg["run_name"] = a.run_name
for kv in a.set:
    k, v = kv.split("=", 1)
    d = cfg
    *path, last = k.split(".")
    for p in path:
        d = d.setdefault(p, {})
    d[last] = yaml.safe_load(v)
requested = a.iterations if a.target_iterations is None else a.target_iterations
if requested is not None and requested <= 0:
    ap.error("el número de iteraciones debe ser positivo")

run_dir = a.results_root / cfg.get("run_name", "mappo")
if a.resume and not (run_dir / "ckpt" / "latest.pt").is_file():
    ap.error(f"no hay checkpoint para reanudar en {run_dir}")
run_dir.mkdir(parents=True, exist_ok=True)
lock_path = run_dir / ".train.lock"
with lock_path.open("a") as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        ap.error(f"otro proceso está entrenando el run {run_dir}")
    if not a.resume and any(path != lock_path for path in run_dir.iterdir()):
        ap.error(f"el run {run_dir} ya existe. Usa --resume o un nombre distinto.")

    tr = MAPPOTrainer(cfg, root=a.results_root)
    try:
        if a.resume:
            tr.resume()
        remaining = a.iterations
        if a.target_iterations is not None:
            remaining = max(0, a.target_iterations - tr.epoch)
            if remaining == 0:
                tr.store.message(f"Objetivo {a.target_iterations} ya alcanzado en epoch={tr.epoch}.")
        tr.train(remaining)
    except ValueError as error:
        ap.error(str(error))
