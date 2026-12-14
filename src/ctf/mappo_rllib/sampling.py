"""EnvRunners síncronos en CPU. Cada proceso mantiene su propia partida y RNG."""
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

import torch
from ray import cloudpickle
from ray.rllib.env.multi_agent_env_runner import MultiAgentEnvRunner

from ctf.env import TEAMS
from ctf.mappo_rllib.selfplay import League


def collect(runner, steps, fragment_length, beta):
    env = runner.env.envs[0].unwrapped
    env.game.set_shaping_scale(beta)
    episodes = []
    while steps:
        count = min(fragment_length, steps)
        episodes.extend(runner.sample(num_timesteps=count, explore=True))
        runner.get_metrics()
        steps -= count
    completed, env.completed = env.completed, []
    return episodes, completed


def _init_worker(config_bytes, cfg, index):
    global _runner, _env
    config = cloudpickle.loads(config_bytes)
    torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS", "1")))
    _runner = MultiAgentEnvRunner(config=config, worker_index=index)
    _env = _runner.env.envs[0].unwrapped
    league = League(cfg["seed"] + 2 * index, cfg["p_past"], cfg["pool_size"])
    _env.start(league, cfg["seed"] * 1000 + index)


def _actors():
    return {t: _runner.module[f"{t}_current"].actor for t in TEAMS}


def _sync(state, snapshot):
    _runner.set_state(state)
    if snapshot:
        _env.league.snapshot(snapshot, _actors())


def _sample(*args):
    return cloudpickle.dumps(collect(_runner, *args))


def _checkpoint():
    return cloudpickle.dumps(dict(league=_env.league.state_dict(), episode=_env.episode_state(),
                                  torch_rng=torch.get_rng_state()))


def _restore(data):
    state = cloudpickle.loads(data)
    _env.league.load_state_dict(state["league"], _actors())
    _env.restore_episode(state["episode"])
    torch.set_rng_state(state["torch_rng"])


class Samplers:
    """Un runner en el proceso principal y, opcionalmente, uno por proceso adicional."""

    def __init__(self, local, config, cfg):
        self.local = local
        self.workers = [
            ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"),
                                initializer=_init_worker, initargs=(cloudpickle.dumps(config), cfg, i))
            for i in range(1, cfg["runners"])
        ]

    def sync(self, state, snapshot=None):
        self.local.set_state(state)
        tasks = [w.submit(_sync, state, snapshot) for w in self.workers]
        for task in tasks:
            task.result()

    def sample(self, size, fragment_length, beta):
        args = (size // (1 + len(self.workers)), fragment_length, beta)
        tasks = [w.submit(_sample, *args) for w in self.workers]
        episodes, completed = collect(self.local, *args)
        for task in tasks:
            more, results = cloudpickle.loads(task.result())
            episodes.extend(more)
            completed.extend(results)
        return episodes, completed

    def checkpoint(self):
        return [cloudpickle.loads(w.submit(_checkpoint).result()) for w in self.workers]

    def restore(self, states):
        for w, state in zip(self.workers, states, strict=True):
            w.submit(_restore, cloudpickle.dumps(state)).result()

    def close(self):
        for w in self.workers:
            w.shutdown()
        self.local.stop()
