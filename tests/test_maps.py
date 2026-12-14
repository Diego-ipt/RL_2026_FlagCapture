"""Escenarios de evaluación y compatibilidad con la generación original."""
import hashlib
from pathlib import Path

import numpy as np
import pytest
import yaml

from ctf.env import CTFParallelEnv
from ctf.maps import generate_map, protected_cells
from ctf.paths import connected

MAPS = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/evaluation_maps.yaml").read_text())


def fingerprint(env):
    return env.walls.tobytes() + b"".join(env.pos[a].tobytes() for a in env.agents)


def test_original_maps_and_spawns():
    env = CTFParallelEnv(**MAPS["M1"])
    digest = hashlib.sha256()
    for seed in range(100):
        env.reset(seed=seed)
        digest.update(fingerprint(env))
    assert digest.hexdigest() == "72b62cb42a2cab1f49ddb8de1be7e5dbe82fd31ed1d896ee74b1c41a99627adf"


@pytest.mark.parametrize("name", MAPS)
def test_scenarios(name):
    cfg = MAPS[name]
    env = CTFParallelEnv(n_per_team=4, **cfg)
    protected = protected_cells(env.size, env.base.values())
    for seed in range(100):
        obs, infos = env.reset(seed=seed)
        assert connected(env.walls)
        assert not any(env.walls[cell] for cell in protected)
        assert all(x.shape == (363,) for x in obs.values())
        assert np.array_equal(env.walls, env.walls[:, ::-1]) == cfg.get("symmetry", True)
        info = infos["blue_0"]
        assert info["obstacle_density"] == env.walls.mean()
        assert info["map_attempts"] == env.map_info["map_attempts"]
        assert not info["map_fallback"]
        if "obstacle_density" in cfg:
            assert abs(env.walls.mean() - cfg["obstacle_density"]) <= 1 / env.size**2
            assert info["map_attempts"] > 0
        if cfg.get("map_type") == "open":
            assert not env.walls.any()
    before = fingerprint(env)
    env.reset(seed=99)
    assert fingerprint(env) == before
    *_, info = env.step(dict.fromkeys(env.agents, 0))
    assert info["red_0"]["obstacle_density"] == env.walls.mean()


def test_fixed_map_explicit_regeneration():
    env = CTFParallelEnv(**MAPS["M4"], fixed_map=True)
    env.reset(seed=17)
    original = fingerprint(env)
    walls = env.walls.copy()
    env.reset(seed=19)
    assert np.array_equal(walls, env.walls)
    env.reset(seed=19, options={"regenerate_map": True})
    assert not np.array_equal(walls, env.walls)
    env.reset(seed=17, options={"regenerate_map": True})
    assert original == fingerprint(env)


def test_manual_inputs(tmp_path):
    path = tmp_path / "arena.txt"
    path.write_text(MAPS["M7"]["map_data"])
    env = CTFParallelEnv(size=12, map_type="manual", map_file=path)
    env.reset(seed=42)
    other = CTFParallelEnv(size=12, map_type="manual", map_data=env.walls.astype(int).tolist())
    other.reset(seed=42)
    assert fingerprint(other) == fingerprint(env)
    assert not env.map_info["symmetry"]


@pytest.mark.parametrize("problem", ["spawn", "neighbor", "disconnected", "binary", "shape", "ascii"])
def test_invalid_manual(problem):
    data = np.zeros((10, 10), int)
    if problem == "spawn":
        data[0, 0] = 1
    elif problem == "neighbor":
        data[5, 1] = 1
    elif problem == "disconnected":
        data[:, 4] = 1
    elif problem == "binary":
        data[4, 4] = 2
    elif problem == "shape":
        data = data[:-1]
    else:
        data = "?"
    with pytest.raises(ValueError):
        CTFParallelEnv(map_type="manual", map_data=data).reset()


def test_no_silent_fallback():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="intentos"):
        generate_map(2, rng, max_tries=2)
    for density in (-0.1, 0.99, 1.1):
        with pytest.raises(ValueError):
            generate_map(10, rng, obstacle_density=density)
    walls, info = generate_map(12, rng, symmetry=False, return_info=True)
    assert connected(walls) and not info["symmetry"] and walls.any()
