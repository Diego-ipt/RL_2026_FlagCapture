"""Exportar los actores de ambos colores para la evaluación sin Ray."""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from _load import actor_bundle  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", help="RUN[:EPOCH] o rllib:RUN[:EPOCH]")
    parser.add_argument("output", type=Path)
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    args = parser.parse_args()
    bundle = actor_bundle(args.spec, args.runs_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        torch.save(bundle, f)


if __name__ == "__main__":
    main()
