"""Liga por color y control de oponentes fuera de las trayectorias de PPO."""
from copy import deepcopy

import numpy as np
import torch

from ctf.env import TEAMS
from ctf.mappo_rllib.env_wrapper import CTFMultiAgentEnv


class League:
    """Una partida activa por EnvRunner local. Random ocupa siempre la primera plaza."""

    def __init__(self, seed, p_past=0.3, pool_size=20):
        if not 0 <= p_past <= 1 or pool_size < 1:
            raise ValueError("Se requiere 0 <= p_past <= 1 y pool_size >= 1")
        self.p_past, self.pool_size = p_past, pool_size
        self.rng = np.random.default_rng(seed)
        self.random_rng = np.random.default_rng(seed + 1)
        self.members = {team: {"random": None} for team in TEAMS}
        self.frozen_team = self.name = self.actor = None

    def assign(self):
        self.frozen_team = self.name = self.actor = None
        if self.rng.random() < self.p_past:
            self.frozen_team = TEAMS[int(self.rng.integers(2))]
            pool = self.members[self.frozen_team]
            self.name = list(pool)[self.rng.integers(len(pool))]
            # La referencia sigue viva aunque la liga deje de ofrecer este rival.
            self.actor = pool[self.name]

    def snapshot(self, name, actors):
        for team, pool in self.members.items():
            pool[name] = deepcopy(actors[team]).requires_grad_(False).eval()
            if len(pool) > self.pool_size:
                del pool[next(key for key in pool if key != "random")]

    @torch.no_grad()
    def actions(self, observations):
        agents = list(observations)
        masks = np.stack([observations[a]["action_mask"] for a in agents])
        if self.actor is None:
            return {a: int(self.random_rng.choice(np.flatnonzero(mask)))
                    for a, mask in zip(agents, masks)}
        local = torch.from_numpy(np.stack([observations[a]["observation"] for a in agents]))
        logits = self.actor(local).masked_fill(~torch.from_numpy(masks), -1e9)
        actions = torch.distributions.Categorical(logits=logits).sample()
        return dict(zip(agents, actions.tolist()))

    def state_dict(self):
        retired = self.actor is not None and self.name not in self.members[self.frozen_team]
        return dict(
            rng=self.rng.bit_generator.state, random_rng=self.random_rng.bit_generator.state,
            frozen_team=self.frozen_team, name=self.name,
            retired=self.actor.state_dict() if retired else None,
            members={team: {k: actor.state_dict() if actor is not None else None
                            for k, actor in pool.items()} for team, pool in self.members.items()},
        )

    def load_state_dict(self, state, actors):
        def restore(team, weights):
            if weights is None:
                return None
            actor = deepcopy(actors[team]).requires_grad_(False).eval()
            actor.load_state_dict(weights)
            return actor

        self.rng.bit_generator.state = state["rng"]
        self.random_rng.bit_generator.state = state["random_rng"]
        self.members = {t: {k: restore(t, v) for k, v in pool.items()}
                        for t, pool in state["members"].items()}
        self.frozen_team, self.name = state["frozen_team"], state["name"]
        self.actor = restore(self.frozen_team, state["retired"])
        if self.frozen_team and self.actor is None:
            self.actor = self.members[self.frozen_team][self.name]


class SelfPlayEnv(CTFMultiAgentEnv):
    """RLlib solo observa agentes entrenables. El juego recibe la acción conjunta."""

    def __init__(self, config=None):
        super().__init__(config)
        self.league = None
        self.completed = []
        self._pending = None

    def start(self, league, seed):
        # El chequeo inicial de espacios de RLlib no debe consumir la semilla del run.
        self.league = league
        self.game.np_random = np.random.default_rng(seed)
        self.game._map = None
        self._begin()

    def _begin(self):
        self.league.assign()
        self._initial_rng = self.game.np_random.bit_generator.state
        self._initial_beta = self.game.shaping_scale
        self._initial_map = self.game._map if self.game.fixed_map else None
        self._history = []
        self._pending = self._select(*super().reset())

    def _select(self, obs, infos):
        self.agents = [a for a in obs if self.game.team(a) != self.league.frozen_team]
        self._opponents = {a: obs[a] for a in obs if a not in self.agents}
        return self._visible(obs), self._visible(infos)

    def _visible(self, data):
        return {k: v for k, v in data.items() if k == "__all__" or k in self.agents}

    def reset(self, *, seed=None, options=None):
        if self.league is None:
            return super().reset(seed=seed, options=options)
        if self._pending is None:
            self._begin()
        result, self._pending = self._pending, None
        return result

    def step(self, action_dict):
        if self.league is None:
            return super().step(action_dict)
        actions = {a: int(v) for a, v in action_dict.items()}
        if self._opponents:
            actions.update(self.league.actions(self._opponents))
        self._history.append((self.game.shaping_scale, actions))
        obs, rewards, term, trunc, infos = super().step(actions)
        visible, info = self._select(obs, infos)
        result = visible, self._visible(rewards), self._visible(term), self._visible(trunc), info
        if term["__all__"]:
            self.completed.append(dict(
                frozen_team=self.league.frozen_team, opponent=self.league.name,
                winner=infos["blue_0"]["winner"], length=self.game.t, returns=self.game.ret.copy(),
            ))
            # Como en el propio, sortear la siguiente partida antes del próximo snapshot.
            self._begin()
        return result

    def episode_state(self):
        # Basta reproducir el prefijo de la partida actual. No se serializan objetos
        # Python de Ray ni se vuelven a muestrear acciones o a entrenar esas filas.
        return dict(rng=self._initial_rng, beta=self._initial_beta, history=self._history,
                    board=None if self._initial_map is None else torch.from_numpy(self._initial_map))

    def restore_episode(self, state):
        self._initial_rng, self._initial_beta = state["rng"], state["beta"]
        self._initial_map = None if state["board"] is None else state["board"].numpy()
        self._history = state["history"]
        self.game.np_random.bit_generator.state = self._initial_rng
        self.game._map = self._initial_map
        self.game.set_shaping_scale(self._initial_beta)
        obs, info = super().reset()
        for beta, actions in self._history:
            self.game.set_shaping_scale(beta)
            obs, _, _, _, info = super().step(actions)
        self._pending = self._select(obs, info)
