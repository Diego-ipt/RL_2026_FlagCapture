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


@pytest.mark.parametrize("n,attackers", [(2, 1), (3, 2), (4, 2)])
@pytest.mark.parametrize("team", ["blue", "red"])
def test_roles_and_posts(n, attackers, team, monkeypatch):
    env = CTFParallelEnv(n_per_team=n, size=12)
    env.reset(seed=42)
    bot = HeuristicPolicy(eps=0)
    goals = {}

    def record(env, a, goal, mask):
        goals[a] = tuple(goal)
        return 0

    monkeypatch.setattr(bot, "_step_towards", record)
    mates = [a for a in env.agents if env.team(a) == team]
    enemy = env.enemy(team)
    bot.act(dict.fromkeys(mates), env)
    assert all(goals[a] == tuple(env.flag[enemy]) for a in mates[:attackers])
    posts = [goals[a] for a in mates[attackers:]]
    assert posts[0] == (6, 2 if team == "blue" else 9)
    assert len(set(posts)) == n - attackers
    env.walls[posts[0]] = True
    bot.act(dict.fromkeys(mates), env)
    assert len({goals[a] for a in mates[attackers:]}) == n - attackers
    assert all(not env.walls[goals[a]] for a in mates[attackers:])
    if n == 4:
        rivals = [f"{enemy}_0", f"{enemy}_1"]
        for i, rival in enumerate(rivals):
            env.pos[rival][:] = (5 + i, 3 if team == "blue" else 8)
        bot.act(dict.fromkeys(mates), env)
        assert {goals[a] for a in mates[attackers:]} == {tuple(env.pos[b]) for b in rivals}


@pytest.mark.parametrize("n", [2, 3, 4])
def test_heuristic_large_asymmetric_both_sides(n):
    env = CTFParallelEnv(size=18, n_per_team=n, symmetry=False, obstacle_density=0.16, max_steps=150)
    _play(env, HeuristicPolicy(1), HeuristicPolicy(2), 42)
    assert not env.agents


def test_guard_must_move_if_stationary_action_is_masked():
    env = CTFParallelEnv()
    env.reset(seed=2)
    bot = HeuristicPolicy(eps=0)
    mask = [False, False, False, True, False, False, False]
    assert bot._step_towards(env, "blue_1", env.pos["blue_1"], mask) == 3


@pytest.mark.parametrize("team,col", [("blue", 2), ("red", 7)])
def test_classic_defender_returns_to_base_when_posts_blocked(team, col):
    env = CTFParallelEnv(n_per_team=2, size=10)
    env.reset(seed=42)
    env.walls[3:8, col] = True
    assert tuple(HeuristicPolicy._guard_post(env, team)) == tuple(env.base[team])
