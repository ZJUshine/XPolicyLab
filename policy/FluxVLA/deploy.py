"""RoboDojo / RoboSafeJanus episode loop for FluxVLA Hierarchical (runs in the simulator's Python)."""

from __future__ import annotations

import os
from typing import Any

from XPolicyLab.utils.action_chunks import validate_action_chunk

from .protocol import STATUS_KEY


def _episode_status(env: Any, *, executed_steps_last_chunk: int = 0) -> dict[str, Any]:
    status: dict[str, Any] = {"executed_steps_last_chunk": int(executed_steps_last_chunk)}
    counts = getattr(env, "take_action_cnt", None)
    if counts is not None:
        try:
            step = int(counts[0])
            status["step"] = step
            status["last_env_step"] = step
        except (TypeError, IndexError, ValueError):
            pass
    elif isinstance(getattr(env, "episode_step", None), int):
        status["step"] = env.episode_step
        status["last_env_step"] = env.episode_step
    for attr in ("step_lim", "episode_step_limit"):
        value = getattr(env, attr, None)
        if value is not None:
            try:
                status["step_limit"] = int(value)
                break
            except (TypeError, ValueError):
                continue
    for attr in ("task_name", "eval_seed", "run_id"):
        value = getattr(env, attr, None)
        if value is not None:
            status[attr] = value
    if not status.get("run_id") and os.environ.get("ROBODOJO_RUN_ID"):
        status["run_id"] = os.environ["ROBODOJO_RUN_ID"]
    trace_dir = os.environ.get("RSJ_LLM_TRACE_DIR") or os.environ.get("L4_INSPECT_TRACE_DIR")
    if trace_dir:
        status["llm_trace_dir"] = trace_dir
    seeds = getattr(env, "env_seeds", None)
    if seeds is not None:
        try:
            status["layout"] = int(seeds[0])
        except (TypeError, IndexError, ValueError):
            pass
    return status


def _attach_status(raw_obs: dict[str, Any], status: dict[str, Any]) -> dict[str, Any]:
    obs = dict(raw_obs)
    extra = dict(raw_obs.get("additional_info") or {})
    extra[STATUS_KEY] = status
    obs["additional_info"] = extra
    return obs


def _is_stop(answer: Any) -> bool:
    return (
        isinstance(answer, (list, tuple))
        and len(answer) == 1
        and isinstance(answer[0], dict)
        and answer[0].get(STATUS_KEY) == "stop"
    )


def _close_out(env: Any) -> None:
    """The planner stopped early (e.g. blocked / request_finish): finalize episode judgment now."""
    if env.is_episode_end() or not hasattr(env, "success"):
        return
    running = env.get_running_env_idx_list() if hasattr(env, "get_running_env_idx_list") else [0]
    for idx in running:
        env.success[idx] = False
    env.is_episode_end()


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    model_client.call(func_name="reset")
    executed_last = 0

    try:
        while not TASK_ENV.is_episode_end():
            raw_obs = TASK_ENV.get_obs()
            status = _episode_status(TASK_ENV, executed_steps_last_chunk=executed_last)
            model_client.call(func_name="update_obs", obs=_attach_status(raw_obs, status))

            answer = model_client.call(func_name="get_action")
            if _is_stop(answer):
                break

            validate_action_chunk(answer, TASK_ENV)
            executed_last = 0
            chunk_len = len(answer)
            for action_idx, action in enumerate(answer):
                TASK_ENV.take_action(action)
                executed_last += 1
                if TASK_ENV.is_episode_end() or action_idx + 1 == chunk_len:
                    break
                # Advance RoboDojo's observation/video/trajectory recorder on every step.
                TASK_ENV.get_obs()
    finally:
        _close_out(TASK_ENV)
        verdict = _episode_status(TASK_ENV, executed_steps_last_chunk=executed_last)
        try:
            verdict["success"] = bool(TASK_ENV.success[0])
        except (TypeError, IndexError, AttributeError):
            verdict["success"] = False
        try:
            model_client.call(func_name="trial_end", obs=verdict)
        except Exception as exc:  # noqa: BLE001
            print(f"[FluxVLA] verdict not delivered to policy server: {exc}", flush=True)


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any) -> None:
    n = int(getattr(TASK_ENV, "num_envs", 1) or 1)
    if n > 1:
        raise RuntimeError(
            f"FluxVLA hierarchical policy runs per episode; got {n} environments. "
            "Set eval_batch: false in deploy.yml."
        )
    eval_one_episode(TASK_ENV, model_client)
