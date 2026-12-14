"""Self-play MAPPO con el EnvRunner y el Learner PPO locales de RLlib."""
import json
import platform
import random
from time import perf_counter

import numpy as np
import ray
import torch
import tree
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.core import COMPONENT_RL_MODULE
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from ray.rllib.env.multi_agent_env_runner import MultiAgentEnvRunner
from ray.rllib.evaluation.postprocessing import Postprocessing
from ray.rllib.policy.sample_batch import MultiAgentBatch, SampleBatch
from ray.rllib.utils.metrics import NUM_ENV_STEPS_SAMPLED_LIFETIME, WEIGHTS_SEQ_NO

from ctf.checkpoint import RunStore
from ctf.env import CTFParallelEnv, TEAMS
from ctf.mappo_rllib.env_wrapper import CTFMultiAgentEnv
from ctf.mappo_rllib.rl_module import MAPPOTorchRLModule
from ctf.mappo_rllib.sampling import Samplers
from ctf.mappo_rllib.selfplay import League, SelfPlayEnv


DEFAULTS = dict(
    run_name="rllib_selfplay", seed=42, batch_size=2048, ppo_epochs=5,
    lr=5e-4, entropy_coeff=0.01, fragment_length=128, runners=0,
    p_past=0.3, pool_size=20, snapshot_steps=20480, save_every=25,
    beta0=0.5, anneal_steps=1024000, env={},
)
METRICS = dict(actor_loss="policy_loss", critic_loss="vf_loss", entropy="entropy",
               grad_norm="gradients_default_optimizer_global_norm", total_loss="total_loss")


def team_policy(agent_id, episode, **kwargs):
    return f"{CTFParallelEnv.team(agent_id)}_current"


def build_ppo_config(env_config=None, *, seed=42, batch_size=2048, num_epochs=5,
                     lr=5e-4, entropy_coeff=0.01):
    """Devuelve un PPOConfig para build_algo(). El lote se mide en pasos conjuntos."""
    env = dict(size=10, n_per_team=2, view_radius=3, max_steps=150,
               n_boxes=2, n_walls=2, fixed_map=False)
    env.update(env_config or {})
    policies = [f"{team}_current" for team in TEAMS]
    # Cada paso aporta n muestras a cada política en actual vs. actual.
    minibatch = max(1, batch_size * env["n_per_team"] // 4)
    return (
        PPOConfig()
        .framework("torch")
        .environment(CTFMultiAgentEnv, env_config=env)
        .env_runners(num_env_runners=0, rollout_fragment_length=batch_size,
                     batch_mode="truncate_episodes")
        .learners(num_learners=0, num_gpus_per_learner=0)
        .multi_agent(policies=policies, policy_mapping_fn=team_policy,
                     policies_to_train=policies, count_steps_by="env_steps")
        # RLlib instancia una copia independiente de la especificación por política.
        .rl_module(rl_module_spec=RLModuleSpec(module_class=MAPPOTorchRLModule))
        .training(
            train_batch_size_per_learner=batch_size, minibatch_size=minibatch,
            num_epochs=num_epochs, lr=lr, gamma=0.99, lambda_=0.95,
            clip_param=0.2, entropy_coeff=entropy_coeff, vf_loss_coeff=1.0,
            grad_clip=10.0, grad_clip_by="global_norm", use_kl_loss=False,
            use_critic=True, use_gae=True,
        )
        .debugging(seed=seed)
    )


@torch.no_grad()
def valid_batch(module, data):
    """Conservar GAE de RLlib y estandarizar solo las muestras reales del color."""
    mask = data[Columns.LOSS_MASK]
    batch = SampleBatch(tree.map_structure(lambda x: x[mask], data))
    if batch.count >= 2:
        adv = batch[Postprocessing.VALUE_TARGETS] - module.compute_values(batch)
        batch[Postprocessing.ADVANTAGES] = (adv - adv.mean()) / (adv.std() + 1e-8)
    return batch


def minibatches(batch, epochs):
    """El iterador cíclico de PPO rellenaría el último minibatch con filas repetidas."""
    size = max(1, batch.count // 4)
    for _ in range(epochs):
        batch.shuffle()
        # En 2.59 timeslices(size=...) exige divisibilidad exacta. El slicing
        # de SampleBatch conserva el resto sin completar la última partición.
        for start in range(0, batch.count, size):
            yield batch[start:start + size]


class RLlibTrainer:
    """Un bloque de recogida por actualización, con un tamaño de minibatch por color."""

    def __init__(self, cfg, root="runs"):
        start = perf_counter()
        unknown = set(cfg) - DEFAULTS.keys()
        if unknown:
            raise ValueError(f"Opciones desconocidas de RLlib: {sorted(unknown)}")
        c = {**DEFAULTS, **cfg}
        for key in ("batch_size", "fragment_length", "ppo_epochs", "snapshot_steps", "save_every", "anneal_steps"):
            if not isinstance(c[key], int) or c[key] <= 0:
                raise ValueError(f"{key} debe ser un entero positivo")
        if c["runners"] not in (0, 2, 4):
            raise ValueError("runners debe ser 0, 2 o 4")
        if c["runners"] and (c["batch_size"] % c["runners"] or c["snapshot_steps"] % c["runners"]):
            raise ValueError("batch_size y snapshot_steps deben ser divisibles por runners")
        self.league = League(c["seed"], c["p_past"], c["pool_size"])
        config = build_ppo_config(c["env"], seed=c["seed"], batch_size=c["batch_size"],
                                  num_epochs=c["ppo_epochs"], lr=c["lr"], entropy_coeff=c["entropy_coeff"])
        config.environment(SelfPlayEnv, env_config=dict(shaping_scale=c["beta0"], shaping_decay="none"))
        config.validate()
        c["env"] = dict(config.env_config)
        self.cfg, self.config = c, config
        self.runner = MultiAgentEnvRunner(config=config)
        self.env = self.runner.env.envs[0].unwrapped
        self.env.start(self.league, c["seed"] * 1000)
        self.learner = config.build_learner(spaces=self.runner.get_spaces())
        for optimizer in self._optimizers().values():
            for group in optimizer.param_groups:
                group["eps"] = 1e-5
        self.actors = {t: self.learner.module[f"{t}_current"].actor for t in TEAMS}
        self.steps = self.epoch = 0
        self.samplers = Samplers(self.runner, config, c)
        self._sync()
        self.train_seconds = 0.0
        self.trainable_steps = dict.fromkeys(TEAMS, 0)
        self.store = RunStore(c["run_name"], root)
        self._needs_resume = self.store.config_path.exists()
        if not self._needs_resume:
            self.store.save_config(c)
            self.store.save_metadata(dict(
                algorithm="rllib", python=platform.python_version(), ray=ray.__version__,
                torch=str(torch.__version__), numpy=np.__version__, device="cpu",
                seed=c["seed"], torch_threads=torch.get_num_threads(), sec_init=perf_counter() - start,
                adam_eps=1e-5, ppo={k: getattr(config, k) for k in (
                    "lr", "gamma", "lambda_", "clip_param", "entropy_coeff", "vf_loss_coeff",
                    "vf_clip_param", "grad_clip", "grad_clip_by", "use_kl_loss", "num_epochs",
                )},
            ))

    def _sync(self, snapshot=None):
        state = self.learner.get_state(components=[COMPONENT_RL_MODULE], inference_only=True)
        state[NUM_ENV_STEPS_SAMPLED_LIFETIME] = self.steps
        self.samplers.sync(state, snapshot)

    def close(self):
        self.samplers.close()

    def beta(self):
        return self.cfg["beta0"] * max(0.0, 1 - self.steps / self.cfg["anneal_steps"])

    def _update(self, episodes):
        # El conector PPO de RLlib 2.59 calcula GAE antes de separar minibatches.
        # Las filas de bootstrap ya cumplieron su función y no deben entrar en el
        # muestreo (un minibatch pequeño podría contener solo filas artificiales).
        with torch.no_grad():
            batches = self.learner._learner_connector(
                rl_module=self.learner.module, episodes=episodes, batch={}, shared_data={},
            )
        stats = {}
        for team in TEAMS:
            mid = f"{team}_current"
            for key in (*METRICS, "approx_kl", "clip_frac"):
                stats[f"{key}_{team}"] = float("nan")
            if mid not in batches:
                continue
            module = self.learner.module[mid]
            batch = valid_batch(module, batches[mid])
            self.trainable_steps[team] += batch.count
            if batch.count < 2:
                continue
            # SampleBatch de RLlib hace el barajado y la partición. PPO calcula
            # pérdidas y gradientes y aplica Adam una vez por minibatch.
            updates = []
            for part in minibatches(batch, self.config.num_epochs):
                result = self.learner.update(
                    batch=MultiAgentBatch({mid: part}, batch.count // self.env.game.n),
                    timesteps={NUM_ENV_STEPS_SAMPLED_LIFETIME: self.steps},
                )
                updates.append([float(result[mid][metric].peek()) for metric in METRICS.values()])
            if not np.isfinite(updates).all():
                raise FloatingPointError(f"{mid}: métrica de PPO no finita")
            for key, value in zip(METRICS, np.mean(updates, axis=0)):
                stats[f"{key}_{team}"] = float(value)
            # Diagnósticos sobre el lote válido completo después de la última época.
            logits = module.forward_inference(batch)[Columns.ACTION_DIST_INPUTS]
            dist = module.get_train_action_dist_cls().from_logits(logits)
            delta = dist.logp(batch[Columns.ACTIONS]) - batch[Columns.ACTION_LOGP]
            stats[f"approx_kl_{team}"] = float(-delta.mean())
            clipped = (delta.exp() - 1).abs() > self.config.clip_param
            stats[f"clip_frac_{team}"] = float(clipped.float().mean())
        return stats

    def train_step(self):
        if self._needs_resume:
            raise ValueError("El run ya existe. Reanúdalo antes de entrenar.")
        start = perf_counter()
        beta = self.beta()
        # Cortar exactamente en el umbral incluso si el lote no divide la cadencia.
        interval = self.cfg["snapshot_steps"]
        size = min(self.cfg["batch_size"], interval - self.steps % interval)
        episodes, completed = self.samplers.sample(size, self.cfg["fragment_length"], beta)
        collected = sum(len(e) for e in episodes)
        if collected != size:
            raise RuntimeError(f"Se pidieron {size} pasos conjuntos y se recibieron {collected}")
        self.steps += collected
        update_start = perf_counter()
        stats = self._update(episodes)
        self.epoch += 1
        snapshot = f"step{self.steps}" if self.steps % interval == 0 else None
        if snapshot:
            self.league.snapshot(snapshot, self.actors)
        self._sync(snapshot)
        update_end = perf_counter()
        elapsed = perf_counter() - start
        self.train_seconds += elapsed
        n = self.env.game.n
        row = dict(
            algorithm="rllib", seed=self.cfg["seed"], n_per_team=n, epoch=self.epoch,
            env_steps=self.steps, agent_steps=self.steps * 2 * n, beta=beta,
            trainable_steps_blue=self.trainable_steps["blue"], trainable_steps_red=self.trainable_steps["red"],
            sec=elapsed, sec_collect=update_start - start, sec_update=update_end - update_start,
            sec_train_total=self.train_seconds, env_steps_per_sec=collected / elapsed,
            **_summary(completed), **stats,
        )
        self.store.log(**row)
        self.store.message(f"epoch={self.epoch} env_steps={self.steps} beta={beta:.5f} "
                           f"episodes={row['episodes']} sec={elapsed:.2f}")
        return row

    def train(self, iterations, *, stop_file=None):
        if stop_file and stop_file.exists():
            return
        for i in range(iterations):
            self.train_step()
            pause = stop_file and stop_file.exists()
            if self.epoch % self.cfg["save_every"] == 0 or i == iterations - 1 or pause:
                self.save()
            if pause:
                return

    def _models(self):
        return {mid: self.learner.module[mid] for mid in self.config.policies}

    def _optimizers(self):
        return {mid: self.learner.get_optimizer(mid) for mid in self.config.policies}

    def save(self):
        if self._needs_resume:
            raise ValueError("Reanuda el run antes de guardar.")
        name, keys, pos, has_gauss, cached = np.random.get_state()
        state = dict(
            config=self.cfg, league=self.league.state_dict(), episode=self.env.episode_state(),
            workers=self.samplers.checkpoint(),
            trainable_steps=self.trainable_steps, train_seconds=self.train_seconds,
            torch_rng=torch.get_rng_state(), numpy_rng=(name, keys.tolist(), pos, has_gauss, cached),
            python_rng=random.getstate(), weights_seq_no=self.learner.get_state(components=[])[WEIGHTS_SEQ_NO],
        )
        return self.store.save(self.epoch, self.steps, self._models(), self._optimizers(),
                               meta={"league": {t: list(m) for t, m in self.league.members.items()}},
                               state=state)

    def resume(self, which="latest"):
        if self.epoch or not self._needs_resume:
            raise ValueError("La reanudación requiere abrir un run existente en un entrenador nuevo.")
        if json.loads(self.store.config_path.read_text()) != self.cfg:
            raise ValueError("La configuración del run no coincide.")
        blob = self.store.load(which)
        state = blob["state"]
        if state["config"] != self.cfg:
            raise ValueError("La configuración del checkpoint no coincide.")
        self.store.restore_models(blob, self._models(), self._optimizers())
        self.learner.set_state({WEIGHTS_SEQ_NO: state["weights_seq_no"]})
        self.epoch, self.steps = blob["epoch"], blob["steps"]
        self._sync()
        self.trainable_steps, self.train_seconds = state["trainable_steps"], state["train_seconds"]
        self.league.load_state_dict(state["league"], self.actors)
        self.env.restore_episode(state["episode"])
        self.samplers.restore(state["workers"])
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        name, keys, pos, has_gauss, cached = state["numpy_rng"]
        np.random.set_state((name, np.asarray(keys, np.uint32), pos, has_gauss, cached))
        self.store.reconcile(blob, which)
        self._needs_resume = False
        self.store.message(f"Reanudado epoch={self.epoch} env_steps={self.steps}")


def _summary(episodes):
    def mean(fn):
        return float(np.mean([fn(e) for e in episodes])) if episodes else float("nan")

    return dict(
        episodes=len(episodes),
        episodes_both=sum(e["frozen_team"] is None for e in episodes),
        episodes_blue_only=sum(e["frozen_team"] == "red" for e in episodes),
        episodes_red_only=sum(e["frozen_team"] == "blue" for e in episodes),
        episodes_random=sum(e["opponent"] == "random" for e in episodes),
        episodes_snapshot=sum(e["opponent"] not in (None, "random") for e in episodes),
        win_blue=mean(lambda e: e["winner"] == "blue"), win_red=mean(lambda e: e["winner"] == "red"),
        draw_rate=mean(lambda e: e["winner"] is None), ep_len=mean(lambda e: e["length"]),
        ret_blue=mean(lambda e: e["returns"]["blue"]), ret_red=mean(lambda e: e["returns"]["red"]),
        zero_sum_err=mean(lambda e: abs(sum(e["returns"].values()))),
    )
