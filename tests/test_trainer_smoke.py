import csv
import json

import numpy as np
import pytest
import torch

from ctf.env import TEAMS
from ctf.mappo.trainer import MAPPOTrainer, build_actor

CFG = {"run_name": "smoke", "n_envs": 2, "T": 16, "save_every": 2, "anneal_epochs": 2,
       "env": {"size": 6, "max_steps": 10}}


@pytest.mark.parametrize("n", (2, 3, 4))
@pytest.mark.parametrize("size", (10, 12, 16))
@torch.no_grad()
def test_network_dimensions(n, size, tmp_path):
    cfg = {
        "opponent": "selfplay",
        "n_envs": 1,
        "env": {"size": size, "n_per_team": n, "n_boxes": 2, "n_walls": 2},
    }
    trainer = MAPPOTrainer(cfg, root=tmp_path)
    env = trainer.envs[0]
    obs, infos = env.reset(seed=42)
    # El mismo actor de 10×10 admite observaciones de los tres tamaños.
    actor = build_actor({**cfg, "env": {**cfg["env"], "size": 10}})
    assert trainer.obs_dim == 359 + n
    assert trainer.state_dim == 6 * size ** 2 + 7 + n
    assert trainer.n_actions == 7

    for team in TEAMS:
        agents = [f"{team}_{i}" for i in range(n)]
        local = torch.from_numpy(np.stack([obs[a] for a in agents]))
        masks = torch.from_numpy(np.stack([infos[a]["action_mask"] for a in agents]))
        states = trainer._state(env, team)
        assert states.shape == (n, 6 * size ** 2 + 7 + n)
        np.testing.assert_array_equal(states[:, :-n], np.broadcast_to(env.state(team), (n, states.shape[1] - n)))
        np.testing.assert_array_equal(states[:, -n:], np.eye(n))
        learner = trainer.learners[team]
        for policy in (learner.actor, actor):
            probs = policy.dist(local, masks).probs
            assert probs.shape == (n, 7)
            assert torch.all(probs[~masks] == 0)
            assert torch.all(probs[masks] > 0)
            torch.testing.assert_close(probs.sum(dim=-1), torch.ones(n))
        values = learner.critic(torch.from_numpy(states))
        assert values.shape == (n,)
        assert torch.isfinite(values).all()


def test_random_mode_and_resume(tmp_path):
    tr = MAPPOTrainer(CFG, root=tmp_path)
    assert list(tr.learners) == ["blue"]
    tr.train(2)
    assert (tmp_path / "smoke" / "ckpt" / "epoch_000002.pt").exists()
    assert tr.beta() == 0.0  # beta llegó a 0 tras anneal_epochs
    tr2 = MAPPOTrainer(CFG, root=tmp_path)
    tr2.resume()
    assert tr2.epoch == 2


def test_selfplay_two_separate_networks(tmp_path):
    cfg = {**CFG, "run_name": "sp", "opponent": "selfplay", "snapshot_every": 1, "save_every": 1,
           "p_past": 0.5, "env": {"size": 8, "n_per_team": 2, "max_steps": 12, "n_boxes": 1, "n_walls": 1}}
    tr = MAPPOTrainer(cfg, root=tmp_path)
    blue, red = tr.learners["blue"], tr.learners["red"]
    assert blue.actor is not red.actor and blue.opt is not red.opt
    initial = {t: [p.detach().clone() for p in tr.learners[t].actor.parameters()] for t in TEAMS}
    tr.train(2)
    for t in TEAMS:
        assert any(not torch.equal(old, current) for old, current in zip(initial[t], tr.learners[t].actor.parameters()))
    # los pesos de cada equipo son independientes
    wb = torch.cat([p.flatten() for p in blue.actor.parameters()])
    wr = torch.cat([p.flatten() for p in red.actor.parameters()])
    assert not torch.allclose(wb, wr)
    blob = torch.load(tmp_path / "sp" / "ckpt" / "latest.pt", weights_only=False)
    assert {"actor_blue", "actor_red", "critic_blue", "critic_red"} <= set(blob["models"])
    assert {"opt_blue", "opt_red"} <= set(blob["optim"])
    assert all(len(tr.league[t].members) == 3 for t in ("blue", "red"))  # random + 2 copias
    tr2 = MAPPOTrainer(cfg, root=tmp_path)
    tr2.resume()
    assert tr2.epoch == 2 and all(len(tr2.league[t].members) == 3 for t in ("blue", "red"))


def test_resume_restores_league_and_reconciles_csv(tmp_path):
    cfg = {**CFG, "opponent": "selfplay", "snapshot_every": 2, "save_every": 5, "p_past": 0.0,
           "anneal_epochs": 10, "env": {"n_per_team": 2, "max_steps": 150}}
    trainer = MAPPOTrainer(cfg, root=tmp_path)
    for control in trainer.ctrl:
        control["red"] = ("random", trainer.random_opp)
    trainer.train(1)
    for control in trainer.ctrl:
        control["red"] = ("learner", None)
    trainer.train(4)

    store = trainer.store
    with store.metrics_path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows[0]["actor_loss_red"] == "nan"
    assert np.isfinite(float(rows[1]["actor_loss_red"]))
    assert [entry["epoch"] for entry in store.list()] == [1, 5]
    assert [m["name"] for m in trainer.league["blue"].members] == ["random", "ep2", "ep4"]
    store.log(**rows[-1])
    store.log(**{**rows[-1], "epoch": 6})
    store.index_path.write_text(json.dumps(store.list()[:-1]))  # latest.pt publicado antes que el índice

    saved_config = store.config_path.read_bytes()
    incompatible = MAPPOTrainer({**cfg, "seed": 1}, root=tmp_path)
    with pytest.raises(ValueError, match="seed"):
        incompatible.resume()
    assert store.config_path.read_bytes() == saved_config

    resumed = MAPPOTrainer(cfg, root=tmp_path)
    resumed.resume()
    saved_state = store.load()["state"]
    assert torch.equal(torch.get_rng_state(), saved_state["torch_rng"])
    assert resumed.random_opp.rng.bit_generator.state == saved_state["random_rng"]
    league_rng = np.random.default_rng()
    league_rng.bit_generator.state = saved_state["league_rng"]
    league_rng.random(cfg["n_envs"])  # asignaciones de los nuevos episodios
    assert resumed.rng.bit_generator.state == league_rng.bit_generator.state
    assert resumed.epoch == 5 and resumed.steps == trainer.steps
    assert resumed.trainable_steps == trainer.trainable_steps
    assert resumed.beta() == trainer.beta()
    assert list(resumed._ep_len) == [0, 0]
    assert [entry["epoch"] for entry in store.list()] == [1, 5]
    for t in TEAMS:
        assert resumed.learners[t].vnorm.state_dict() == trainer.learners[t].vnorm.state_dict()
        assert resumed.learners[t].opt.state
        expected, actual = trainer.league[t].members, resumed.league[t].members
        assert [(m["name"], m["wr"]) for m in actual] == [(m["name"], m["wr"]) for m in expected]
        for old, new in zip(expected[1:], actual[1:]):
            for a, b in zip(old["policy"].actor.parameters(), new["policy"].actor.parameters()):
                assert not b.requires_grad and torch.equal(a, b)

    frozen = resumed.league["red"].members[1]["policy"]
    before = [p.clone() for p in frozen.actor.parameters()]
    for control in resumed.ctrl:
        control["red"] = ("ep2", frozen)
    resumed.train(1)
    assert resumed.trainable_steps["red"] == trainer.trainable_steps["red"]
    assert all(torch.equal(a, b) for a, b in zip(before, frozen.actor.parameters()))
    assert store.load()["epoch"] == 6
    with store.metrics_path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert [int(row["epoch"]) for row in rows] == list(range(1, 7))
    assert int(rows[-1]["env_steps"]) == 6 * cfg["n_envs"] * cfg["T"]


def test_legacy_checkpoint_and_csv_remain_readable(tmp_path):
    cfg = {**CFG, "opponent": "selfplay", "p_past": 0.0}
    trainer = MAPPOTrainer(cfg, root=tmp_path)
    store = trainer.store
    steps = cfg["n_envs"] * cfg["T"]
    store.log(epoch=1, env_steps=steps, sec=1.0)
    store.save(1, steps, trainer._models(), trainer._optims())

    resumed = MAPPOTrainer(cfg, root=tmp_path)
    resumed.resume()
    assert [m["name"] for m in resumed.league["blue"].members] == ["random", "ep1"]
    assert resumed.trainable_steps["blue"] is None
    resumed.train(1)
    with store.metrics_path.open(newline="") as file:
        first, second = csv.DictReader(file)
    assert first["sec"] == "1.0" and first["algorithm"] == ""
    assert second["algorithm"] == "propio" and np.isfinite(float(second["actor_loss_blue"]))


def test_rollout_timeout_and_fragment_bootstrap(tmp_path):
    cfg = {**CFG, "opponent": "selfplay", "p_past": 0.0, "n_envs": 1, "T": 3,
           "env": {"max_steps": 2}}
    trainer = MAPPOTrainer(cfg, root=tmp_path)
    data, _ = trainer.collect()
    for t, (buffer, adv, _) in data.items():
        np.testing.assert_array_equal(buffer.dones[:, 0, 0], [0, 1, 0])
        assert buffer.valid.all()
        assert np.take_along_axis(buffer.amask, buffer.actions[..., None], axis=-1).all()
        np.testing.assert_allclose(adv[1], buffer.rewards[1] - buffer.values[1])
        next_value = trainer.learners[t].value(trainer._state(trainer.envs[0], t))
        np.testing.assert_allclose(
            adv[2, 0], buffer.rewards[2, 0] + trainer.cfg["gamma"] * next_value - buffer.values[2, 0]
        )
