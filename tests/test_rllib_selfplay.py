"""Protocolo de liga, reloj, aislamiento de PPO y persistencia."""
import csv
from collections import Counter
from contextlib import closing

import numpy as np
import pytest
import torch

from ctf.env import CTFParallelEnv, TEAMS
from ctf.mappo_rllib.selfplay import League, SelfPlayEnv
from ctf.mappo_rllib.trainer import RLlibTrainer


def weights(model):
    return torch.nn.utils.parameters_to_vector(model.parameters()).detach()


def test_uniform_league_and_masked_opponents():
    league = League(42, pool_size=3)
    actors = {t: torch.nn.Linear(2, 7) for t in TEAMS}
    for actor in actors.values():
        torch.nn.init.zeros_(actor.weight)
        torch.nn.init.zeros_(actor.bias)
    for k in range(4):
        league.snapshot(f"step{k}", actors)
    for pool in league.members.values():
        assert list(pool) == ["random", "step2", "step3"]

    counts = Counter()
    for _ in range(20000):
        league.assign()
        counts[league.frozen_team, league.name] += 1
    assert counts[None, None] / 20000 == pytest.approx(0.70, abs=0.015)
    for t in TEAMS:
        for name in league.members[t]:
            assert counts[t, name] / 20000 == pytest.approx(0.05, abs=0.006)

    obs = dict(observation=np.ones(2, np.float32), action_mask=np.array([0, 1, 0, 0, 1, 0, 0], bool))
    inputs = {i: obs for i in range(2000)}
    for actor in league.members["red"].values():
        league.actor = actor
        sampled = Counter(league.actions(inputs).values())
        assert set(sampled) == {1, 4}
        assert sampled[1] / len(inputs) == pytest.approx(0.5, abs=0.05)


def test_reward_and_timeout_match_game_across_beta_change():
    config = dict(max_steps=14, n_per_team=1)
    env = SelfPlayEnv(config)
    env.start(League(42, p_past=0), seed=42)
    env.reset()
    game = CTFParallelEnv(**config)
    game.reset(seed=42)
    # Partida con bandera en movimiento para que el cambio de beta sea observable.
    for g in (env.game, game):
        g.pos["blue_0"] = np.array([5, 8])
        g.pos["red_0"] = np.array([0, 9])
        g.flag["red"] = g.pos["blue_0"].copy()
        g.holder["red"] = "blue_0"
        g._refresh_paths()
    total = 0
    for i in range(14):
        beta = 0.5 if i < 2 else 0.25
        game.set_shaping_scale(beta)
        env.game.set_shaping_scale(beta)
        actions = {"blue_0": 4 if i < 2 else 0, "red_0": 0}
        _, rewards, term, trunc, _ = env.step(actions)
        _, expected, _, timeout, _ = game.step(actions)
        assert rewards == expected
        assert rewards["blue_0"] == -rewards["red_0"]
        if i == 2:
            assert rewards["blue_0"] != 0
        total += rewards["blue_0"]
        assert term["__all__"] == timeout["blue_0"] == (i == 13)
        assert not any(trunc.values())
    assert total == pytest.approx(0)


def test_checkpoint_retains_evicted_active_actor_and_optimizer(tmp_path):
    cfg = dict(seed=5, batch_size=6, ppo_epochs=2, anneal_steps=18, snapshot_steps=6,
               p_past=1.0, pool_size=2, env=dict(max_steps=10))
    with closing(RLlibTrainer(cfg, tmp_path)) as trainer:
        # Al paso 10 se elige el rojo del paso 6. Al 12 sale del pool elegible.
        assert trainer.league.frozen_team == "blue"
        original = weights(trainer.learner.module["blue_current"])
        first = trainer.train_step()
        assert first["beta"] == 0.5 and np.isnan(first["actor_loss_blue"])
        assert torch.equal(original, weights(trainer.learner.module["blue_current"]))
        assert not trainer.learner.get_optimizer("blue_current").state
        second = trainer.train_step()
        assert second["beta"] == pytest.approx(1 / 3)
        assert trainer.trainable_steps == {"blue": 4, "red": 20}
        league = trainer.league
        assert (league.frozen_team, league.name) == ("red", "step6")
        assert trainer.env.game.t == 2
        assert all(list(pool) == ["random", "step12"] for pool in league.members.values())
        active = league.actor
        frozen = weights(active)
        calls = []
        active.register_forward_hook(lambda model, inputs, output: calls.append(output.requires_grad))
        trainer.save()
        saved = trainer.store.load()
        assert saved["state"]["league"]["retired"] is not None
        assert saved["state"]["weights_seq_no"] > 0
        # El bloque entero usa ese rival retirado. PPO no recibe muestras rojas.
        red = weights(trainer.learner.module["red_current"])
        blue = weights(trainer.learner.module["blue_current"])
        third = trainer.train_step()
        assert third["beta"] == pytest.approx(1 / 6)
        assert calls == [False] * 6
        assert league.actor is active and torch.equal(frozen, weights(active))
        assert not active.training
        assert all(not p.requires_grad and p.grad is None for p in active.parameters())
        assert set(active.parameters()).isdisjoint(trainer.actors["red"].parameters())
        assert np.isnan(third["actor_loss_red"]) and np.isfinite(third["actor_loss_blue"])
        assert torch.equal(red, weights(trainer.learner.module["red_current"]))
        assert not torch.equal(blue, weights(trainer.learner.module["blue_current"]))
        after = weights(trainer.learner.module["blue_current"])
        assert trainer.trainable_steps == {"blue": 16, "red": 20}
        positions = trainer.env.game.state()

    with closing(RLlibTrainer(cfg, tmp_path)) as restored:
        with pytest.raises(ValueError, match="Reanúdalo"):
            restored.train_step()
        restored.resume()
        assert restored.steps == 12 and restored.epoch == 2 and restored.env.game.t == 2
        assert restored.league.rng.bit_generator.state == saved["state"]["league"]["rng"]
        assert restored.league.random_rng.bit_generator.state == saved["state"]["league"]["random_rng"]
        assert restored.league.name == "step6" and restored.league.frozen_team == "red"
        assert torch.equal(weights(restored.league.actor), frozen)
        for t in TEAMS:
            pool = restored.league.members[t]
            assert list(pool) == ["random", "step12"]
            torch.testing.assert_close(pool["step12"].state_dict(), saved["state"]["league"]["members"][t]["step12"])
            assert all(not p.requires_grad and p.grad is None for p in pool["step12"].parameters())
            mid = f"{t}_current"
            torch.testing.assert_close(restored.learner.get_optimizer(mid).state_dict(), saved["optim"][mid])
            assert torch.equal(weights(restored.runner.module[mid].actor), weights(restored.actors[t]))
        restored.train_step()
        np.testing.assert_array_equal(restored.env.game.state(), positions)
        torch.testing.assert_close(weights(restored.learner.module["blue_current"]), after)
        assert restored.train_step()["beta"] == 0
        assert restored.beta() == 0
        with restored.store.metrics_path.open() as file:
            assert [int(row["epoch"]) for row in csv.DictReader(file)] == [1, 2, 3, 4]


@pytest.mark.parametrize("n", [2, 3, 4])
def test_live_and_historical_rollouts(n, tmp_path):
    cfg = dict(batch_size=32, snapshot_steps=48, anneal_steps=64, ppo_epochs=1,
               env=dict(max_steps=8, n_per_team=n))
    with closing(RLlibTrainer(cfg, tmp_path)) as trainer:
        rows = [trainer.train_step() for _ in range(4)]
        assert [r["env_steps"] for r in rows] == [32, 48, 80, 96]
        assert [r["beta"] for r in rows] == [0.5, 0.25, 0.125, 0]
        assert sum(r["episodes"] for r in rows) == 12
        assert all(r["zero_sum_err"] == 0 for r in rows)
        assert sum(r["episodes_both"] for r in rows) > 0
        for row in rows:
            for t in TEAMS:
                assert np.isfinite(row[f"approx_kl_{t}"])
                assert 0 <= row[f"clip_frac_{t}"] <= 1
        for t in TEAMS:
            assert list(trainer.league.members[t]) == ["random", "step48", "step96"]
            trained = sum(row["episodes_both"] + row[f"episodes_{t}_only"] for row in rows)
            assert trainer.trainable_steps[t] == trained * n * 8
            assert torch.equal(weights(trainer.runner.module[f"{t}_current"].actor), weights(trainer.actors[t]))
