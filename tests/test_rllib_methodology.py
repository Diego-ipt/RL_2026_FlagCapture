"""Compara observaciones, GAE y uso de muestras sobre los mismos datos."""
import csv
import json
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from ray.rllib.connectors.connector_v2 import ConnectorV2
from ray.rllib.core.columns import Columns
from ray.rllib.evaluation.postprocessing import Postprocessing
from ray.rllib.policy.sample_batch import SampleBatch

from ctf.mappo.buffer import compute_gae
from ctf.mappo.networks import Actor, Critic
from ctf.mappo_rllib.calibration import evaluate, ranking
from ctf.mappo_rllib.policy import LocalPolicy
from ctf.mappo_rllib.trainer import RLlibTrainer, minibatches, valid_batch

ROOT = Path(__file__).resolve().parents[1]
MATRIX = yaml.safe_load((ROOT / "configs/rllib_experiments.yaml").read_text())


@torch.no_grad()
def test_ctde_and_gae_on_same_rollouts(tmp_path):
    cfg = dict(batch_size=20, fragment_length=7, env=dict(max_steps=12), p_past=0)
    with closing(RLlibTrainer(cfg, tmp_path)) as tr:
        episodes, _ = tr.samplers.sample(20, 7, 0.5)
        assert [(len(e), e.is_done) for e in episodes] == [(7, False), (5, True), (2, False), (6, False)]
        expected = {mid: [] for mid in tr.config.policies}
        for sa in ConnectorV2.single_agent_episode_iterator(episodes, agents_that_stepped_only=False):
            module = tr.learner.module[sa.module_id]
            # Mismos pesos, entradas y acciones para ambas implementaciones.
            actor, critic = Actor(361, 7), Critic(609)
            actor.net.load_state_dict(module.actor.state_dict())
            critic.net.load_state_dict(module.critic.state_dict())
            data = {k: torch.as_tensor(v) for k, v in sa.get_observations().items()}
            probs = actor.dist(data["observation"], data["action_mask"]).probs
            forward = module.forward_train({Columns.OBS: data})
            torch.testing.assert_close(probs, forward[Columns.ACTION_DIST_INPUTS].softmax(-1))
            values = critic(data["global_state"])
            torch.testing.assert_close(values, module.compute_values({Columns.OBS: data}))
            done = np.zeros(len(sa), dtype=bool)
            done[-1] = sa.is_terminated
            adv, targets = compute_gae(np.asarray(sa.get_rewards(), np.float32), values[:-1].numpy(),
                                       done, values[-1].numpy())
            expected[sa.module_id].append((adv, targets))
        batches = tr.learner._learner_connector(rl_module=tr.learner.module, episodes=episodes,
                                                 batch={}, shared_data={})
        for mid, data in batches.items():
            batch = valid_batch(tr.learner.module[mid], data)
            assert batch.count == 40
            adv, targets = [torch.from_numpy(np.concatenate(x)) for x in zip(*expected[mid])]
            torch.testing.assert_close(batch[Postprocessing.VALUE_TARGETS], targets, atol=1e-6, rtol=1e-5)
            normalized = (adv - adv.mean()) / (adv.std() + 1e-8)
            torch.testing.assert_close(batch[Postprocessing.ADVANTAGES], normalized, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("count", [2, 10, 15, 1024, 4098])
def test_minibatches_no_repeated_rows(count):
    batch = SampleBatch({"obs": torch.arange(count)})
    mb = max(1, count // 4)
    parts = iter(minibatches(batch, 5))
    for _ in range(5):
        epoch = [next(parts)["obs"] for _ in range(0, count, mb)]
        assert all(len(x) == mb for x in epoch[:-1])
        assert torch.equal(torch.cat(epoch).sort().values, torch.arange(count))
    assert next(parts, None) is None


def test_budget_and_variants(tmp_path):
    own = yaml.safe_load((ROOT / "configs/selfplay_2v2_walls_fix.yaml").read_text())
    base = yaml.safe_load((ROOT / "configs/rllib_selfplay.yaml").read_text())
    assert base["env"] == own["env"]
    assert base["fragment_length"] == own["T"]
    assert base["batch_size"] == own["T"] * own["n_envs"] == 2048
    assert base["anneal_steps"] == own["anneal_epochs"] * 2048
    assert base["snapshot_steps"] == own["snapshot_every"] * 2048
    assert own["pfsp_power"] == 0
    for key in ("p_past", "pool_size", "beta0", "ppo_epochs"):
        assert base[key] == own[key]
    for variant, (lr, entropy) in zip("ABC", [(5e-4, .01), (3e-4, .01), (5e-4, .02)]):
        params = MATRIX["variants"][variant]
        with closing(RLlibTrainer({**base, **params, "run_name": variant}, tmp_path)) as tr:
            assert tr.config.count_steps_by == "env_steps"
            assert tr.config.gamma == own["gamma"] and tr.config.lambda_ == own["lam"]
            assert tr.config.clip_param == own["clip"] and not tr.config.use_kl_loss
            assert tr.config.vf_loss_coeff == own["vf_coef"] and tr.config.grad_clip == own["max_grad_norm"]
            assert tr.config.lr == lr and tr.config.entropy_coeff == entropy
            for opt in tr._optimizers().values():
                assert opt.param_groups[0]["eps"] == 1e-5 and opt.param_groups[0]["lr"] == lr


def test_paired_validation_and_ranking(tmp_path):
    with closing(RLlibTrainer(dict(batch_size=16, ppo_epochs=1, env=dict(max_steps=10)), tmp_path)) as tr:
        tr.train(1)
        policy = LocalPolicy(tr.store.load(), 361)
        obs = tr.env.game._obs_all()
        masks = {a: tr.env.game.action_mask(a) for a in obs}
        actions = policy.act(obs, masks=masks)
        for a, x in obs.items():
            mid = f"{tr.env.game.team(a)}_current"
            local = {"observation": torch.from_numpy(x), "action_mask": torch.from_numpy(masks[a])}
            out = tr.runner.module[mid].forward_inference({Columns.OBS: local})
            assert actions[a] == out[Columns.ACTION_DIST_INPUTS].argmax().item()
            assert masks[a][actions[a]]
        scores = evaluate(tr.store.dir, 2, MATRIX["calibration"]["validation_seed"])
        with (tr.store.dir / "validation.csv").open() as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == 8
        for a, b in zip(rows[::2], rows[1::2]):
            assert a["side"] != b["side"] and a["scenario_hash"] == b["scenario_hash"]
            assert a["seed"] == b["seed"] and a["opponent"] == b["opponent"]
        assert ranking({**scores, "heuristic_blue": 1}) > ranking({**scores, "heuristic_blue": 0})


def test_experiment_plans_separate_seeds(tmp_path):
    def preview(*args):
        result = subprocess.run([sys.executable, str(ROOT / "scripts/run_rllib_experiments.py"), *args],
                                check=True, text=True, capture_output=True)
        return [line for line in result.stdout.splitlines() if "--run-name" in line]

    calibration = preview("calibrate", "--variants", "A", "B", "C")
    assert len(calibration) == 3
    assert all("seed=42 env.n_per_team=2" in line and "anneal_steps=256000" in line for line in calibration)
    extended = preview("calibrate", "--variants", "A", "B", "C", "--runners", "4",
                       "--calibration-iterations", "300", "--anneal-epochs", "500",
                       "--eval-every", "50", "--results-root", str(tmp_path))
    assert len(extended) == 3
    assert all("--target-iterations 300 " in line and "runners=4 anneal_steps=1024000" in line
               for line in extended)
    bench = preview("benchmark", "--runners", "0", "2", "4")
    assert len(bench) == 9 and all("seed=42 " in line for line in bench)
    jobs = preview("train", "--variants", "B")
    assert len(jobs) == 9
    report = tmp_path / "selection.json"
    report.write_text(json.dumps(dict(variant="B", params=MATRIX["variants"]["B"],
                                     smoke=False, results={"B": {"random_ok": True}})))
    assert preview("train", "--selection", str(report)) == jobs
    for n in (2, 3, 4):
        for seed in (0, 1, 2):
            assert any(f"rllib_{n}v{n}_s{seed} " in line and "--target-iterations 600 " in line
                       and "lr=0.0003 " in line and "anneal_steps=1024000" in line for line in jobs)
