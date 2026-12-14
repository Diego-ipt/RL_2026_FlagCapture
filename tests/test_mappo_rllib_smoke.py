"""Muestreo y PPO reales en CPU sin iniciar un clúster Ray."""
import numpy as np
import pytest
import torch
from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner
from ray.rllib.connectors.connector_v2 import ConnectorV2
from ray.rllib.core.columns import Columns
from ray.rllib.env.multi_agent_env_runner import MultiAgentEnvRunner
from ray.rllib.evaluation.postprocessing import Postprocessing

from ctf.mappo_rllib.trainer import build_ppo_config


@pytest.fixture
def components(request):
    n = getattr(request, "param", 2)
    config = build_ppo_config(dict(n_per_team=n, max_steps=10), batch_size=32, num_epochs=2)
    config.validate()
    runner = MultiAgentEnvRunner(config=config)
    try:
        learner = config.build_learner(spaces=runner.get_spaces())
        runner.module.set_state(learner.module.get_state(inference_only=True))
        yield config, runner, learner
    finally:
        runner.stop()


@torch.no_grad()
def test_gae_uses_final_global_state_only_for_live_fragment(components):
    config, runner, learner = components
    episodes = runner.sample(num_timesteps=13)
    assert [(len(e), e.is_done) for e in episodes] == [(10, True), (3, False)]
    # El conector de PPO añade una fila por agente y fragmento. Conservar
    # primero los estados reales para contrastarlos con esas filas de bootstrap.
    final = {mid: [] for mid in config.policies}
    for sa in ConnectorV2.single_agent_episode_iterator(episodes, agents_that_stepped_only=False):
        final[sa.module_id].append(sa.get_observations(-1)["global_state"])
    batches = learner._learner_connector(
        rl_module=learner.module, episodes=episodes, batch={}, shared_data={},
    )
    for mid, batch in batches.items():
        extra = torch.where(~batch[Columns.LOSS_MASK])[0]
        last = extra - 1
        states = batch[Columns.OBS]["global_state"][extra]
        torch.testing.assert_close(states, torch.from_numpy(np.stack(final[mid])))
        assert batch[Columns.TERMINATEDS][last].tolist() == [True, True, False, False]
        assert batch[Columns.TRUNCATEDS][last].tolist() == [False, False, True, True]
        bootstrap = learner.module[mid].critic(states).squeeze(-1)
        expected = batch[Columns.REWARDS][last]
        expected[2:] += config.gamma * bootstrap[2:]
        torch.testing.assert_close(batch[Postprocessing.VALUE_TARGETS][last], expected)


def _weights(network):
    return torch.nn.utils.parameters_to_vector(network.parameters()).detach()


@pytest.mark.parametrize("components", [2, 3, 4], indirect=True)
def test_ppo_updates_both_teams(components):
    config, runner, learner = components
    assert isinstance(learner, PPOTorchLearner)
    assert set(learner.module.keys()) == {"blue_current", "red_current"}
    blue, red = learner.module["blue_current"], learner.module["red_current"]
    assert set(blue.parameters()).isdisjoint(red.parameters())
    assert learner.get_optimizer("blue_current") is not learner.get_optimizer("red_current")
    before = {}
    for mid in config.policies:
        assert not hasattr(runner.module[mid], "critic")
        module = learner.module[mid]
        before[mid] = _weights(module.actor), _weights(module.critic)
        assert torch.equal(_weights(runner.module[mid].actor), before[mid][0])

    episodes = runner.sample(num_timesteps=config.train_batch_size_per_learner)
    assert sum(len(e) for e in episodes) == 32
    for episode in episodes:
        assert len(episode.agent_episodes) == 2 * config.env_config["n_per_team"]
        for agent, trajectory in episode.agent_episodes.items():
            assert trajectory.module_id == f"{agent.split('_')[0]}_current"
            masks = trajectory.get_observations()["action_mask"][:-1]
            assert masks[np.arange(len(trajectory)), trajectory.get_actions()].all()

    results = learner.update(
        episodes=episodes, num_epochs=config.num_epochs, minibatch_size=config.minibatch_size,
        shuffle_batch_per_epoch=config.shuffle_batch_per_epoch,
    )
    for mid in config.policies:
        for metric in ("total_loss", "policy_loss", "vf_loss", "entropy",
                       "gradients_default_optimizer_global_norm"):
            assert np.isfinite(results[mid][metric].peek())
        module = learner.module[mid]
        for network, old in zip((module.actor, module.critic), before[mid]):
            current = _weights(network)
            assert torch.isfinite(current).all() and not torch.equal(current, old)
