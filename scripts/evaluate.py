"""Enfrenta dos políticas (mitad de las partidas de cada lado).
docker compose run --rm ctf python scripts/evaluate.py --a sp_2v2 --b random
docker compose run --rm ctf python scripts/evaluate.py --a sp_2v2:400 --b sp_2v2:50
docker compose run --rm ctf python scripts/evaluate.py --a heuristic --b random
docker compose run --rm ctf python scripts/evaluate.py --a sp_2v2 --b heuristic --env size=14 max_steps=210
Política: 'random', 'heuristic', 'RUN' (último checkpoint) o 'RUN:EPOCH'."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

from _load import make_policy  # noqa: E402
from _match import make_env, parse_overrides, play  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--a", "--run", dest="a", required=True, help="política evaluada")
ap.add_argument("--b", "--opponent", dest="b", default="random", help="rival")
ap.add_argument("--episodes", type=int, default=200)
ap.add_argument("--stochastic", action="store_true")
ap.add_argument("--seed", type=int, default=12345)
ap.add_argument("--config", default="configs/selfplay_2v2_walls.yaml",
                help="mapa a usar si ninguna política es un run entrenado (p. ej. heuristic vs random)")
ap.add_argument("--env", nargs="*", default=[], metavar="CLAVE=VALOR",
                help="cambia el mapa de evaluación, p. ej. --env size=14 n_walls=4 max_steps=210")
a = ap.parse_args()

pa, na, cfg = make_policy(a.a, a.seed, a.stochastic)
pb, nb, cfg_b = make_policy(a.b, a.seed + 1, a.stochastic)
if cfg is None and cfg_b is None:
    import yaml
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
over = parse_overrides(a.env)
env = make_env((cfg or cfg_b)["env"], over)
games = play(pa, pb, env, a.episodes, a.seed)

res = [g["result"] for g in games]
n = len(res)
mapa = " ".join(f"{k}={v}" for k, v in over.items())
print(f"A={na} vs B={nb} ({n} partidas, mitad por lado, {'estocástico' if a.stochastic else 'greedy'})"
      + (f" | mapa: {mapa}" if mapa else ""))
print(f"A: win={res.count('win') / n:.2%} draw={res.count('draw') / n:.2%} loss={res.count('loss') / n:.2%} "
      f"len={np.mean([g['len'] for g in games]):.1f} return_A={np.mean([g['ret'] for g in games]):.3f} "
      f"|ret_A+ret_B|={np.mean([g['zs'] for g in games]):.1e}")
for sd in ("blue", "red"):
    rr = [g["result"] for g in games if g["side"] == sd]
    print(f"   A como {sd:4s}: win={rr.count('win') / len(rr):.0%} draw={rr.count('draw') / len(rr):.0%} "
          f"loss={rr.count('loss') / len(rr):.0%}")
