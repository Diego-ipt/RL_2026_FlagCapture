"""Políticas de evaluación en CPU. No requiere Ray ni construye críticos."""
import json
from pathlib import Path

import numpy as np
import torch

from ctf.env import N_ACTIONS, TEAMS
from ctf.mappo.heuristic import HeuristicPolicy
from ctf.mappo.networks import Actor
from ctf.mappo.opponents import RandomPolicy


def actor_bundle(spec, root="runs"):
    """Extrae únicamente los dos actores y la procedencia del checkpoint."""
    if spec.startswith("actors:"):
        return torch.load(spec.removeprefix("actors:"), map_location="cpu", weights_only=True)
    rllib = spec.startswith("rllib:")
    run, _, epoch = spec.removeprefix("rllib:").partition(":")
    folder = Path(root) / run
    file = "latest.pt" if epoch in ("", "latest") else f"epoch_{int(epoch):06d}.pt"
    cfg = json.loads((folder / "config.json").read_text())
    blob = torch.load(folder / "ckpt" / file, map_location="cpu", weights_only=True, mmap=True)
    models = blob["models"]
    if rllib != ("blue_current" in models):
        raise ValueError(f"Selector incorrecto para {run}. Usa rllib:RUN para RLlib y RUN para propio.")
    if epoch not in ("", "latest") and blob["epoch"] != int(epoch):
        raise ValueError(f"Checkpoint incompatible con {spec}")
    actors = {}
    for team in TEAMS:
        if rllib:
            state = models[f"{team}_current"]
            actors[team] = {"net." + k.removeprefix("actor."): v for k, v in state.items()
                            if k.startswith("actor.")}
        else:
            key = f"actor_{team}"
            if key not in models and cfg.get("opponent") == "random":
                key = "actor_blue"
            actors[team] = models[key]
    return dict(algorithm="rllib" if rllib else "propio", run=run, epoch=blob["epoch"],
                steps=blob.get("steps"), config=cfg, actors=actors)


class FrozenPolicy:
    def __init__(self, bundle, seed, stochastic):
        self.bundle = bundle
        cfg = bundle["config"]
        env = cfg["env"]
        dim = 7 * (2 * env.get("view_radius", 3) + 1)**2 + env.get("n_per_team", 2) + 16
        self.actors = {}
        for team in TEAMS:
            actor = Actor(dim, N_ACTIONS, hidden=cfg.get("hidden", 128))
            actor.load_state_dict(bundle["actors"][team])
            self.actors[team] = actor.eval().requires_grad_(False)
        self.stochastic = stochastic
        self.generator = torch.Generator().manual_seed(seed)

    @torch.inference_mode()
    def act(self, obs, env=None, masks=None):
        out = {}
        for team, actor in self.actors.items():
            keys = [a for a in obs if a.startswith(team + "_")]
            if not keys:
                continue
            local = torch.from_numpy(np.stack([obs[a] for a in keys]))
            valid = torch.from_numpy(np.stack([masks[a] if masks is not None else env.action_mask(a)
                                               for a in keys])).bool()
            logits = actor.net(local).masked_fill(~valid, -torch.inf)
            if self.stochastic:
                actions = torch.multinomial(logits.softmax(-1), 1, generator=self.generator).flatten()
            else:
                actions = logits.argmax(-1)
            out.update(zip(keys, actions.tolist()))
        return out


def load_actors(run, epoch="latest", root="runs"):
    bundle = actor_bundle(f"{run}:{epoch}", root)
    return FrozenPolicy(bundle, 0, False).actors, bundle["config"], bundle["epoch"]


def make_policy(spec, seed=0, stochastic=False, root="runs"):
    if spec in (None, "random"):
        return RandomPolicy(seed), "random", None
    if spec == "heuristic":
        return HeuristicPolicy(seed), "heuristic", None
    bundle = actor_bundle(spec, root)
    policy = FrozenPolicy(bundle, seed, stochastic)
    return policy, f"{bundle['run']}@{bundle['epoch']}", bundle["config"]
