"""El bot heurístico solo elige acciones válidas y le gana con holgura a Random."""
import numpy as np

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


def test_heuristic_beats_random_both_sides():
    env = CTFParallelEnv(size=10, n_per_team=2, max_steps=150, n_boxes=2, n_walls=2)
    h, r = HeuristicPolicy(0), RandomPolicy(1)
    wins = 0
    for k in range(40):
        if k % 2 == 0:
            wins += _play(env, h, r, k) == "blue"
        else:
            wins += _play(env, r, h, k) == "red"
    assert wins / 40 >= 0.8, wins
