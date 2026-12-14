"""Partidas de validación del heurístico actual contra Random."""
import pytest

from ctf.env import CTFParallelEnv
from ctf.mappo.heuristic import HeuristicPolicy
from ctf.mappo.opponents import RandomPolicy


def _play(env, blue, red, seed):
    obs, info = env.reset(seed=seed)
    while env.agents:
        masks = {a: info[a]["action_mask"] for a in env.agents}
        acts = {**blue.act({k: o for k, o in obs.items() if k.startswith("blue")}, env, masks),
                **red.act({k: o for k, o in obs.items() if k.startswith("red")}, env, masks)}
        for a, x in acts.items():
            assert masks[a][x], (a, x, masks[a])
        obs, _, _, _, info = env.step(acts)
    return info["blue_0"]["winner"]


@pytest.mark.parametrize("n", (2, 3, 4))
def test_heuristic_vs_random_both_sides(n):
    env = CTFParallelEnv(size=10, n_per_team=n, max_steps=150, n_boxes=2, n_walls=2)
    h, r = HeuristicPolicy(0), RandomPolicy(1)
    results = {"blue": [], "red": []}
    for k in range(100):
        side = "blue" if k % 2 == 0 else "red"
        blue, red = (h, r) if side == "blue" else (r, h)
        results[side].append(_play(env, blue, red, k))
    if n == 2:
        # Mantener el criterio original sobre las primeras 40 partidas.
        assert sum(winner == side for side, winners in results.items() for winner in winners[:20]) >= 32
    for side, winners in results.items():
        wins = winners.count(side)
        draws = winners.count(None)
        print(f"{n}v{n} heurístico {side}: {wins}/{draws}/{len(winners) - wins - draws} V/E/D")
