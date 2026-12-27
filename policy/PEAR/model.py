"""XPolicyLab entry point for the PEAR Direct EEF policy (runs inside the policy server)."""

from __future__ import annotations

from XPolicyLab.model_template import ModelTemplate

from .agent import PearPolicyHost


class Model(ModelTemplate):
    def __init__(self, deploy_cfg):
        super().__init__()
        self.host = PearPolicyHost(dict(deploy_cfg))
        self.model = self.host

    def reset(self):
        return self.host.reset()

    def update_obs(self, obs):
        return self.host.update_obs(obs)

    def get_action(self):
        return self.host.get_action()

    def pop_step_meta(self):
        return self.host.pop_step_meta()

    def on_trial_end(self, result=None):
        return self.host.on_trial_end(result)

    def update_obs_batch(self, obs_list):
        raise NotImplementedError("PEAR drives one conversation per policy server (eval_batch: false)")

    def get_action_batch(self, env_idx_list=None):
        raise NotImplementedError("PEAR drives one conversation per policy server (eval_batch: false)")
