"""RoboDojo / RoboSafeJanus episode loop for PEAR (runs in the simulator's Python).

Combines PEAR's official `MotionController` (32-seed CuRobo IK + waypoint interpolation
in the RoboDojo client process) with the XPolicyLab WebSocket policy server hosting the
PEAR multi-turn VLM conversation.
"""

from __future__ import annotations

import os
from typing import Any

from .controller import MotionController
from .protocol import CAMERA_NAME_BY_KEY, STATUS_KEY


def _episode_status(
    env: Any, *, state: dict[str, Any] | None = None, last_outcome: str | None = None
) -> dict[str, Any]:
    status: dict[str, Any] = {}
    if state is not None:
        status["state"] = state
    if last_outcome is not None:
        status["last_outcome"] = last_outcome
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


def _slim_obs(raw_obs: dict[str, Any], pear_status: dict[str, Any]) -> dict[str, Any]:
    """Send only the 3 RGB camera frames, instruction, and PEAR state over WebSocket."""
    raw_vision = raw_obs.get("vision") or {}
    vision: dict[str, dict[str, Any]] = {}
    for cam_key in CAMERA_NAME_BY_KEY:
        cam_fields = raw_vision.get(cam_key)
        if isinstance(cam_fields, dict) and "color" in cam_fields:
            vision[cam_key] = {"color": cam_fields["color"]}
    extra = dict(raw_obs.get("additional_info") or {})
    extra[STATUS_KEY] = pear_status
    return {
        "instruction": str(raw_obs.get("instruction") or ""),
        "vision": vision,
        "additional_info": extra,
    }


def _is_wait(answer: Any) -> bool:
    return (
        isinstance(answer, (list, tuple))
        and len(answer) == 1
        and isinstance(answer[0], dict)
        and answer[0].get(STATUS_KEY) == "wait"
    )


def _extract_action(answer: Any) -> dict[str, dict[str, float]] | None:
    if (
        isinstance(answer, (list, tuple))
        and len(answer) == 1
        and isinstance(answer[0], dict)
        and answer[0].get(STATUS_KEY) == "action"
        and isinstance(answer[0].get("action"), dict)
    ):
        return answer[0]["action"]
    return None


def _close_out(env: Any) -> None:
    """The agent stopped before RoboDojo ended the episode: run final judgement now."""
    if env.is_episode_end() or not hasattr(env, "success"):
        return
    running = env.get_running_env_idx_list() if hasattr(env, "get_running_env_idx_list") else [0]
    for idx in running:
        env.success[idx] = False
    env.is_episode_end()


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    model_client.call(func_name="reset")
    controller: MotionController | None = None
    last_outcome: str | None = None

    try:
        while not TASK_ENV.is_episode_end():
            raw_obs = TASK_ENV.get_obs()
            if controller is None:
                if getattr(TASK_ENV, "robot_manager", None) is not None:
                    controller = MotionController(TASK_ENV, raw_obs)
            state = controller.state() if controller is not None else {}
            status = _episode_status(TASK_ENV, state=state, last_outcome=last_outcome)
            model_client.call(func_name="update_obs", obs=_slim_obs(raw_obs, status))

            answer = model_client.call(func_name="get_action")
            while _is_wait(answer):
                answer = model_client.call(func_name="get_action")
            action = _extract_action(answer)
            if action is None:
                break
            if controller is None:
                raise RuntimeError("PEAR requires RoboDojo robot_manager and its CuRobo IK solver")

            last_outcome = controller.move(action)
            if last_outcome == "done" or TASK_ENV.is_episode_end():
                break
    finally:
        _close_out(TASK_ENV)
        verdict = _episode_status(
            TASK_ENV,
            state=controller.state() if controller is not None else None,
            last_outcome=last_outcome,
        )
        try:
            verdict["success"] = bool(TASK_ENV.success[0])
        except (TypeError, IndexError, AttributeError):
            verdict["success"] = False
        try:
            model_client.call(func_name="trial_end", obs=verdict)
        except Exception as exc:  # noqa: BLE001
            print(f"[PEAR] verdict not delivered to policy server: {exc}", flush=True)


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any) -> None:
    n = int(getattr(TASK_ENV, "num_envs", 1) or 1)
    if n > 1:
        raise RuntimeError(
            f"PEAR runs one conversation per environment; got {n} environments. Set eval_batch: false in deploy.yml."
        )
    eval_one_episode(TASK_ENV, model_client)
