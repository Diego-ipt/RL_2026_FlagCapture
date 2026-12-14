"""Actor de evaluación en CPU. La carga solo reconstruye la red local."""
from math import sqrt

import numpy as np
import torch
from torch import nn

from ctf.env import N_ACTIONS, TEAMS


def mlp(inputs, outputs, output_gain):
    def layer(in_dim, out_dim, gain):
        linear = nn.Linear(in_dim, out_dim)
        nn.init.orthogonal_(linear.weight, gain)
        nn.init.zeros_(linear.bias)
        return linear

    return nn.Sequential(
        layer(inputs, 128, sqrt(2)), nn.Tanh(),
        layer(128, 128, sqrt(2)), nn.Tanh(),
        layer(128, outputs, output_gain),
    )


class LocalPolicy:
    def __init__(self, checkpoint, obs_dim):
        self.actors = {}
        for team in TEAMS:
            weights = checkpoint["models"][f"{team}_current"]
            actor = mlp(obs_dim, N_ACTIONS, 0.01)
            actor.load_state_dict({k.removeprefix("actor."): v for k, v in weights.items()
                                   if k.startswith("actor.")})
            self.actors[team] = actor.eval().requires_grad_(False)

    @torch.inference_mode()
    def act(self, obs, env=None, masks=None):
        actions = {}
        for team, actor in self.actors.items():
            agents = [a for a in obs if a.startswith(team + "_")]
            if not agents:
                continue
            local = torch.from_numpy(np.stack([obs[a] for a in agents]))
            mask = torch.from_numpy(np.stack([masks[a] if masks is not None else env.action_mask(a)
                                              for a in agents]))
            best = actor(local).masked_fill(~mask.bool(), -1e9).argmax(-1)
            actions.update(zip(agents, best.tolist()))
        return actions
