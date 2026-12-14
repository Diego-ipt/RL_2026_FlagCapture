"""Adaptación simultánea de PettingZoo a RLlib para Capture the Flag."""
import numpy as np
from gymnasium import spaces
from ray.rllib.env.multi_agent_env import MultiAgentEnv

from ctf.env import CTFParallelEnv, N_ACTIONS, TEAMS


class CTFMultiAgentEnv(MultiAgentEnv):
    def __init__(self, config=None):
        super().__init__()
        self.game = game = CTFParallelEnv(**(config or {}))
        self.possible_agents = game.possible_agents.copy()
        # El plantel es fijo, incluso al entregar la última observación a RLlib.
        self.agents = self.possible_agents.copy()
        self.action_spaces = {a: game.action_space(a) for a in self.agents}
        state_dim = 6 * game.size**2 + 7 + game.n
        self.observation_spaces = {
            a: spaces.Dict({
                "observation": game.observation_space(a),
                "action_mask": spaces.Box(0, 1, (N_ACTIONS,), dtype=np.bool_),
                "global_state": spaces.Box(0.0, 1.0, (state_dim,), dtype=np.float32),
            })
            for a in self.agents
        }
        ids = np.eye(game.n, dtype=np.float32)
        self._ids = {a: ids[int(a.split("_")[1])] for a in self.agents}

    def _observations(self, local, infos):
        # Tomar una instantánea por color antes de avanzar o reiniciar el juego.
        states = {team: self.game.state(team) for team in TEAMS}
        return {
            a: {
                "observation": obs,
                "action_mask": infos[a]["action_mask"],
                "global_state": np.concatenate([states[self.game.team(a)], self._ids[a]]),
            }
            for a, obs in local.items()
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        local, infos = self.game.reset(seed=seed, options=options)
        return self._observations(local, infos), infos

    def step(self, action_dict):
        local, rewards, won, timeout, infos = self.game.step(action_dict)
        # El timeout de CTF liquida el marcador y termina la partida. Los cortes
        # de rollout los hace EnvRunner y conservan su bootstrap en GAE.
        terminated = {a: won[a] or timeout[a] for a in local}
        terminated["__all__"] = all(terminated.values())
        truncated = dict.fromkeys(terminated, False)
        return self._observations(local, infos), rewards, terminated, truncated, infos

    def close(self):
        self.game.close()
