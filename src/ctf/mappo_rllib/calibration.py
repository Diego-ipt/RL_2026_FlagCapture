"""Validación emparejada M1 para elegir los hiperparámetros de RLlib."""
import csv
import hashlib
from statistics import mean

import torch

from ctf.checkpoint import _atomic_path
from ctf.env import CTFParallelEnv, TEAMS
from ctf.mappo.heuristic import HeuristicPolicy
from ctf.mappo.opponents import RandomPolicy
from ctf.mappo_rllib.policy import LocalPolicy


def evaluate(run_dir, pairs, first_seed, *, epoch=None):
    name = "latest" if epoch is None else f"epoch_{epoch:06d}"
    output = "validation.csv" if epoch is None else f"validation_{epoch:06d}.csv"
    checkpoint = torch.load(run_dir / "ckpt" / f"{name}.pt", map_location="cpu", weights_only=True)
    if epoch is not None and checkpoint["epoch"] != epoch:
        raise ValueError(f"Checkpoint incompatible con la iteración {epoch}")
    cfg = checkpoint["state"]["config"]
    if cfg["seed"] != 42 or cfg["env"]["n_per_team"] != 2:
        raise ValueError("La calibración solo admite 2v2 y semilla 42.")
    env = CTFParallelEnv(**{**cfg["env"], "shaping_scale": 0.0})
    policy = LocalPolicy(checkpoint, env.observation_space("blue_0").shape[0])
    rows = []
    for name, bot_class in (("heuristic", HeuristicPolicy), ("random", RandomPolicy)):
        for pair in range(pairs):
            seed = first_seed + pair
            for side in TEAMS:
                obs, infos = env.reset(seed=seed)
                board = hashlib.sha256(env.walls.tobytes())
                for a in env.possible_agents:
                    board.update(env.pos[a].tobytes())
                bot = bot_class(seed=seed + 100000)
                while env.agents:
                    masks = {a: info["action_mask"] for a, info in infos.items()}
                    ours = {a: x for a, x in obs.items() if env.team(a) == side}
                    theirs = {a: x for a, x in obs.items() if env.team(a) != side}
                    actions = policy.act(ours, masks=masks) | bot.act(theirs, env, masks)
                    obs, _, _, _, infos = env.step(actions)
                winner = infos["blue_0"]["winner"]
                rows.append(dict(opponent=name, pair=pair, seed=seed, side=side,
                                 scenario_hash=board.hexdigest(), winner=winner or "draw",
                                 length=env.t, score=0.5 if winner is None else float(winner == side)))
    env.close()
    with _atomic_path(run_dir / output) as temp, temp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return summarize(rows)


def summarize(rows):
    scores = {}
    for rival in ("heuristic", "random"):
        for side in TEAMS:
            games = [r for r in rows if r["opponent"] == rival and r["side"] == side]
            scores[f"{rival}_{side}"] = mean(r["score"] for r in games)
            scores[f"wins_{rival}_{side}"] = mean(r["score"] == 1 for r in games)
    scores["draws"] = mean(r["score"] == 0.5 for r in rows)
    scores["random_ok"] = all(scores[f"wins_random_{t}"] > 0.5 for t in TEAMS)
    return scores


def ranking(scores):
    """Primero exigir mayoría de victorias contra Random por ambos lados."""
    heuristic = [scores[f"heuristic_{t}"] for t in TEAMS]
    return (scores["random_ok"], mean(heuristic), min(heuristic), -scores["draws"],
            mean(scores[f"random_{t}"] for t in TEAMS))
