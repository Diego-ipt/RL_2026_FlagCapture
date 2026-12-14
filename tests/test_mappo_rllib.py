"""Contrato del wrapper y separación entre política y valor."""
import numpy as np
import pytest
import torch
from ray.rllib.core.columns import Columns
from ray.rllib.utils.pre_checks.env import check_multiagent_environments

from ctf.env import CTFParallelEnv, TEAMS
from ctf.mappo_rllib.env_wrapper import CTFMultiAgentEnv
from ctf.mappo_rllib.rl_module import MAPPOTorchRLModule


@pytest.mark.parametrize("n", [2, 3, 4])
def test_wrapper_matches_game_through_timeout(n):
    config = dict(n_per_team=n, n_boxes=2, n_walls=2, max_steps=3)
    env = CTFMultiAgentEnv(config)
    check_multiagent_environments(env)
    ref = CTFParallelEnv(**config)
    obs, _ = env.reset(seed=42)
    local, infos = ref.reset(seed=42)
    for t in range(4):
        assert set(obs) == set(ref.possible_agents)
        for a, data in obs.items():
            assert env.get_observation_space(a).contains(data)
            assert env.get_action_space(a).n == 7
            np.testing.assert_array_equal(data["observation"], local[a])
            np.testing.assert_array_equal(data["action_mask"], infos[a]["action_mask"])
            team, i = a.split("_")
            expected = np.concatenate([ref.state(team), np.eye(n)[int(i)]])
            np.testing.assert_array_equal(data["global_state"], expected)
        if t == 3:
            break
        # Este egocéntrico acerca a ambos colores al centro cuando está libre.
        actions = {a: 3 if o["action_mask"][3] else 0 for a, o in obs.items()}
        obs, rew, term, trunc, _ = env.step(actions)
        local, expected_rew, _, timeout, infos = ref.step(actions)
        assert rew == expected_rew
        assert term == {**timeout, "__all__": t == 2}
        assert trunc == dict.fromkeys(term, False)


def test_victory_returns_terminal_state_and_winner():
    env = CTFMultiAgentEnv()
    env.reset(seed=42)
    game = env.game
    game.pos["blue_0"] = game.base["blue"].copy()
    game.holder["red"] = "blue_0"
    game.flag["red"] = game.pos["blue_0"].copy()
    obs, _, term, trunc, infos = env.step(dict.fromkeys(env.agents, 0))
    assert term == dict.fromkeys([*env.agents, "__all__"], True)
    assert not any(trunc.values())
    for a in env.agents:
        assert infos[a]["winner"] == "blue"
        np.testing.assert_array_equal(obs[a]["global_state"][:-game.n], game.state(game.team(a)))


@pytest.mark.parametrize("team", TEAMS)
def test_only_critic_uses_global_state(team):
    env = CTFMultiAgentEnv()
    obs, _ = env.reset(seed=42)
    agents = [f"{team}_0", f"{team}_1"]
    module = MAPPOTorchRLModule(
        observation_space=env.get_observation_space(agents[0]),
        action_space=env.get_action_space(agents[0]),
        model_config={},
    )
    data = {k: torch.from_numpy(np.stack([obs[a][k] for a in agents])) for k in obs[agents[0]]}
    state = data.pop("global_state").requires_grad_()
    full = {Columns.OBS: {**data, "global_state": state}}
    changed = {Columns.OBS: {**data, "global_state": torch.zeros_like(state)}}
    local = {Columns.OBS: data}
    mask = data["action_mask"]
    assert mask.any(dim=1).all() and (~mask).any()
    for forward in (module.forward_inference, module.forward_exploration, module.forward_train):
        logits = forward(full)[Columns.ACTION_DIST_INPUTS]
        assert torch.equal(logits, forward(changed)[Columns.ACTION_DIST_INPUTS])
        assert torch.equal(logits, forward(local)[Columns.ACTION_DIST_INPUTS])
        probs = logits.softmax(-1)
        assert (probs[~mask] == 0).all() and (probs[mask] > 0).all()

    logits[mask].sum().backward()
    assert state.grad is None and all(p.grad is None for p in module.critic.parameters())
    assert any(p.grad is not None for p in module.actor.parameters())
    module.zero_grad(set_to_none=True)
    values = module.compute_values(full)
    assert values.shape == (2,) and not torch.allclose(values, module.compute_values(changed))
    values.sum().backward()
    assert state.grad.abs().sum() > 0
    assert all(p.grad is None for p in module.actor.parameters())
