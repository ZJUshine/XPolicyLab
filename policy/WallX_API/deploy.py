"""Evaluation loop for X2Robot Wall-X MaaS API policy."""

from __future__ import annotations

from XPolicyLab.utils.action_chunks import validate_action_chunk


def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name="reset")

    obs = TASK_ENV.get_obs()
    while not TASK_ENV.is_episode_end():
        actions = model_client.call(func_name="infer", obs=obs)
        validate_action_chunk(actions, TASK_ENV)
        for action in actions:
            TASK_ENV.take_action(action)
            if TASK_ENV.is_episode_end():
                return
            obs = TASK_ENV.get_obs()
