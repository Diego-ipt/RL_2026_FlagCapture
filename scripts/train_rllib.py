"""Entrenamiento local de MAPPO con la liga de RLlib."""
import argparse
import fcntl
import os
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ctf.mappo_rllib.trainer import RLlibTrainer  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/rllib_selfplay.yaml"))
    parser.add_argument("--results-root", type=Path, default=Path("runs"))
    parser.add_argument("--run-name")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-file", type=Path, help="pausar tras el siguiente bloque y guardar")
    budget = parser.add_mutually_exclusive_group(required=True)
    budget.add_argument("--iterations", type=int, help="actualizaciones adicionales")
    budget.add_argument("--target-iterations", type=int, help="total de actualizaciones deseado")
    parser.add_argument("--set", nargs="*", default=[], help="p. ej. seed=42 env.n_per_team=3")
    args = parser.parse_args()
    if (args.iterations if args.iterations is not None else args.target_iterations) <= 0:
        parser.error("el número de iteraciones debe ser positivo")
    cfg = yaml.safe_load(args.config.read_text())
    for item in args.set:
        key, sep, value = item.partition("=")
        if not sep:
            parser.error(f"se esperaba clave=valor, recibido {item}")
        section = cfg
        if key.startswith("env."):
            section = cfg.setdefault("env", {})
            key = key[4:]
        section[key] = yaml.safe_load(value)
    if args.run_name:
        cfg["run_name"] = args.run_name
    run_dir = args.results_root / cfg["run_name"]
    if args.resume and not (run_dir / "ckpt" / "latest.pt").is_file():
        parser.error(f"no hay checkpoint en {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_path = run_dir / ".train.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"otro proceso está entrenando en {run_dir}")
        if not args.resume and any(p != lock_path for p in run_dir.iterdir()):
            parser.error(f"el run {run_dir} ya existe. Usa --resume u otro nombre.")
        torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS", "1")))
        trainer = RLlibTrainer(cfg, root=args.results_root)
        try:
            if args.resume:
                trainer.resume()
            elif args.stop_file:
                # La cola también puede reanudar antes del primer guardado periódico.
                trainer.save()
            count = args.iterations
            if args.target_iterations is not None:
                count = max(0, args.target_iterations - trainer.epoch)
            trainer.store.message(f"Objetivo epoch={trainer.epoch + count}")
            trainer.train(count, stop_file=args.stop_file)
            if args.stop_file and args.stop_file.exists():
                trainer.store.message(f"Pausa solicitada en epoch={trainer.epoch}")
                sys.exit(75)
        finally:
            trainer.close()


if __name__ == "__main__":
    main()
