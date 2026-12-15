"""Mapas asimétricos: siguen siendo conexos y respetan las celdas protegidas."""
import numpy as np

from ctf.env import CTFParallelEnv
from ctf.maps import generate_map, protected_cells
from ctf.paths import connected


def test_asymmetric_maps_valid_and_not_mirrored():
    size = 14
    bases = [np.array([size // 2, 0]), np.array([size // 2, size - 1])]
    prot = protected_cells(size, bases)
    rng = np.random.default_rng(0)
    mirrored = 0
    for _ in range(30):
        w = generate_map(size, rng, 4, 4, bases=bases, symmetric=False)
        assert connected(w)
        assert not any(w[c] for c in prot)
        mirrored += bool((w == w[:, ::-1]).all())
    assert mirrored < 5  # casi nunca sale simétrico por azar


def test_env_asymmetric_episode_runs():
    env = CTFParallelEnv(size=14, n_per_team=2, max_steps=50, n_boxes=4, n_walls=4, symmetric_map=False)
    obs, info = env.reset(seed=3)
    while env.agents:
        acts = {a: int(np.flatnonzero(info[a]["action_mask"])[0]) for a in env.agents}
        obs, _, _, _, info = env.step(acts)
