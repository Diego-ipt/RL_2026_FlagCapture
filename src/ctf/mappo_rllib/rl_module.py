"""Actor local enmascarado y función de valor centralizada de un equipo."""
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.apis import InferenceOnlyAPI, ValueFunctionAPI
from ray.rllib.core.rl_module.torch.torch_rl_module import TorchRLModule

from ctf.mappo_rllib.policy import mlp


class MAPPOTorchRLModule(TorchRLModule, ValueFunctionAPI, InferenceOnlyAPI):
    def setup(self):
        self.actor = mlp(self.observation_space["observation"].shape[0], self.action_space.n, 0.01)
        if not self.inference_only:
            self.critic = mlp(self.observation_space["global_state"].shape[0], 1, 1.0)

    def get_non_inference_attributes(self):
        return ["critic"]

    def _forward(self, batch, **kwargs):
        # RLlib usa esta misma ruta para explorar, inferir y recalcular log π en PPO.
        obs = batch[Columns.OBS]
        logits = self.actor(obs["observation"])
        masked = logits.masked_fill(~obs["action_mask"].bool(), -1e9)
        return {Columns.ACTION_DIST_INPUTS: masked}

    def compute_values(self, batch, embeddings=None):
        # Tanto GAE como la pérdida de valor pasan por esta función en el Learner.
        return self.critic(batch[Columns.OBS]["global_state"]).squeeze(-1)
