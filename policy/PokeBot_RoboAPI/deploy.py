"""Evaluation loop for PokeBot RoboAPI cloud policy (with session receipt & graceful close)."""

from __future__ import annotations

from XPolicyLab.utils.action_chunks import validate_action_chunk


def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    prev_executed = None
    last_chunk_len = 0
    interrupted = False

    try:
        obs = TASK_ENV.get_obs()
        while not TASK_ENV.is_episode_end():
            if prev_executed is not None:
                obs = dict(obs)
                obs["_prev_executed_steps"] = prev_executed
            actions = model_client.call(func_name="infer", obs=obs)
            validate_action_chunk(actions, TASK_ENV)
            last_chunk_len = len(actions)
            executed = 0
            for action in actions:
                TASK_ENV.take_action(action)
                executed += 1
                if TASK_ENV.is_episode_end():
                    prev_executed = executed
                    interrupted = executed < last_chunk_len
                    return
                obs = TASK_ENV.get_obs()
            prev_executed = executed
    finally:
        model_client.call(
            func_name="close_session",
            obs={"executed_steps": prev_executed or 0, "interrupted": interrupted},
        )
