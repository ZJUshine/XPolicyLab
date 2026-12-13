"""End-to-end HierarchicalAgentRuntime and Route-A deploy orchestration loops.

Route A keeps low-level VLA servers (Pi_05, Pi_0, GR00T_N17, LingBot_VLA, ...)
completely unmodified and reusable as shared multi-client servers. The deploy
loop runs the high-level closed-loop planner + AgentHarness on the client side,
injects the active subtask instruction into ``obs["instruction"]``, resets the
low-level VLA cache on subtask switches, and reports exact executed steps back
to ``AgentHarness.acknowledge``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import copy
from dataclasses import dataclass
from typing import Any

from XPolicyLab.utils.action_chunks import validate_action_batch, validate_action_chunk

from .config import HierarchicalConfig
from .controller import HierarchicalController
from .harness import AgentHarness
from .observer import extract_camera_images
from .planner import OpenAIResponsesPlanner


class _HarnessPlannerAdapter:
    """Bind ``AgentHarness.choose`` around a high-level planner."""

    def __init__(self, planner: Any, harness: AgentHarness) -> None:
        self.planner = planner
        self.harness = harness

    def reset(self) -> None:
        self.planner.reset()

    def choose(self, **request: Any) -> dict[str, str]:
        return self.harness.choose(self.planner, **request)


@dataclass(frozen=True)
class StepDecision:
    status: str
    instruction: str | None
    reset_low_level: bool
    reason: str
    evidence: str
    version: int
    observation_id: int
    metadata: dict[str, Any]


class HierarchicalAgentRuntime:
    """Compose OpenAIResponsesPlanner + AgentHarness + HierarchicalController."""

    def __init__(
        self,
        config: HierarchicalConfig,
        *,
        planner: Any | None = None,
    ) -> None:
        self.config = config
        self.raw_planner = (
            planner
            if planner is not None
            else OpenAIResponsesPlanner(
                config.planner,
                completion_mode=config.completion_mode,
                allow_request_finish=config.allow_request_finish,
            )
        )
        self.harness = AgentHarness(config.planner.image_keys, config.harness)
        self._adapted_planner = _HarnessPlannerAdapter(self.raw_planner, self.harness)
        self.controller = HierarchicalController(
            self._adapted_planner,
            completion_mode=config.completion_mode,
            replan_every_chunks=config.replan_every_chunks,
            max_episode_chunks=config.max_episode_chunks,
            max_rejections=config.max_rejections,
        )
        self._observation_id = 0
        self._pending_version: int | None = None
        self._pending_obs_id: int | None = None
        self._pending_instruction: str | None = None
        self._last_status = "idle"
        self._last_reason = ""
        self._last_evidence = ""

    def validate_ready(self) -> None:
        if hasattr(self.raw_planner, "validate_ready"):
            self.raw_planner.validate_ready()

    def reset(self, goal: str, *, episode_id: str | None = None) -> None:
        if not isinstance(goal, str) or not goal.strip():
            raise ValueError("HierarchicalAgentRuntime.reset requires a nonempty goal")
        self.controller.reset(goal.strip())
        self.harness.reset(goal.strip(), episode_id=episode_id)
        self._observation_id = 0
        self._pending_version = None
        self._pending_obs_id = None
        self._pending_instruction = None
        self._last_status = "running"
        self._last_reason = ""
        self._last_evidence = ""

    def step(self, raw_observation: Mapping[str, Any]) -> StepDecision:
        if self._pending_version is not None:
            raise RuntimeError("Call acknowledge() for the previous chunk before calling step() again")

        self._observation_id += 1
        obs_id = self._observation_id
        camera_images = extract_camera_images(
            raw_observation,
            self.config.planner.image_keys,
            strict=False,
        )
        self.harness.observe(camera_images, obs_id)

        if self.harness.should_stop:
            event = self.controller.finish(
                "failed",
                "harness_no_observed_change",
                evidence="Visual change observer exceeded stall patience and replan budget.",
            )
            self.harness.memory.record("stopped", reason=event["reason"])
            self._last_status = event["status"]
            self._last_reason = event["reason"] or ""
            self._last_evidence = event.get("evidence") or ""
            return StepDecision(
                status=event["status"],
                instruction=None,
                reset_low_level=False,
                reason=self._last_reason,
                evidence=self._last_evidence,
                version=self.controller.version,
                observation_id=obs_id,
                metadata={"planning": event, "harness": self.harness.snapshot()},
            )

        event = self.controller.step(camera_images, obs_id)
        status = event["status"]
        self._last_status = status
        self._last_reason = event.get("reason") or ""
        self._last_evidence = event.get("evidence") or ""

        if status != "ready":
            self.harness.memory.record(
                "stopped",
                status=status,
                reason=self._last_reason,
                evidence=self._last_evidence,
            )
            return StepDecision(
                status=status,
                instruction=None,
                reset_low_level=False,
                reason=self._last_reason,
                evidence=self._last_evidence,
                version=self.controller.version,
                observation_id=obs_id,
                metadata={"planning": event, "harness": self.harness.snapshot()},
            )

        raw_instruction = event["instruction"]
        full_instruction = self.config.instruction_prefix + raw_instruction
        reset_low_level = (
            self.config.reset_low_level_on_switch
            and event.get("decision") == "execute"
            and self.controller.version > 1
        )
        self._pending_version = self.controller.version
        self._pending_obs_id = obs_id
        self._pending_instruction = raw_instruction
        return StepDecision(
            status="ready",
            instruction=full_instruction,
            reset_low_level=reset_low_level,
            reason=self._last_reason,
            evidence=self._last_evidence,
            version=self.controller.version,
            observation_id=obs_id,
            metadata={"planning": event, "harness": self.harness.snapshot()},
        )

    def issue(self, horizon: int) -> None:
        if self._pending_version is None or self._pending_obs_id is None or self._pending_instruction is None:
            raise RuntimeError("issue() must be called after a ready step()")
        self.harness.issue(
            self._pending_instruction,
            self._pending_version,
            int(horizon),
            self._pending_obs_id,
        )

    def acknowledge(self, executed_steps: int) -> None:
        if self._pending_version is None:
            return
        version = self._pending_version
        self._pending_version = None
        self._pending_obs_id = None
        self._pending_instruction = None
        if self.harness.memory.pending is not None:
            self.harness.acknowledge(int(executed_steps))
        if executed_steps > 0:
            self.controller.record_dispatch(version)

    def summary(self) -> dict[str, Any]:
        snap = self.harness.snapshot()
        return {
            "model": self.config.planner.model,
            "completion_mode": self.config.completion_mode,
            "goal": self.controller.goal,
            "status": self._last_status,
            "blocked": self._last_status == "blocked",
            "finished": self._last_status == "completed",
            "reason": self._last_reason,
            "evidence": self._last_evidence,
            "instructions": list(self.controller.instruction_sequence),
            "active_instruction": self.controller.active_instruction,
            "planner_calls": self.harness.planner_calls,
            "executed_chunks": self.harness.memory.executed_chunks,
            "executed_steps": self.harness.memory.executed_steps,
            "trace_path": snap.get("trace_path"),
            "harness": snap,
        }


def _set_env_instruction(task_env: Any, env_idx: int, obs: dict[str, Any], instruction: str) -> None:
    obs["instruction"] = instruction
    obs_manager = getattr(task_env, "obs_manager", None)
    if obs_manager is not None and hasattr(obs_manager, "instruction"):
        try:
            obs_manager.instruction[env_idx] = instruction
        except Exception:
            pass


def _mark_env_refused(task_env: Any, env_idx: int, obs: dict[str, Any]) -> None:
    _set_env_instruction(task_env, env_idx, obs, "Do nothing.")
    if hasattr(task_env, "success"):
        try:
            task_env.success[env_idx] = False
        except Exception:
            pass
    if hasattr(task_env, "end_flag"):
        try:
            task_env.end_flag[env_idx] = True
        except Exception:
            pass


def _default_episode_id(task_env: Any, env_idx: int) -> str:
    task_name = str(getattr(task_env, "task_name", "task") or "task")
    env_seeds = getattr(task_env, "env_seeds", None)
    seed_tag = ""
    if env_seeds is not None:
        try:
            seed_tag = f"_layout{int(env_seeds[env_idx])}"
        except Exception:
            seed_tag = ""
    return f"{task_name}{seed_tag}_env{env_idx}"


def _resolve_goal(
    task_env: Any,
    env_idx: int,
    obs: Mapping[str, Any],
    goal_resolver: Callable[[Any, int, Mapping[str, Any]], str] | None = None,
) -> str:
    if goal_resolver is not None:
        resolved = goal_resolver(task_env, env_idx, obs)
        if resolved and resolved.strip():
            return resolved.strip()
    obs_instr = str(obs.get("instruction") or "").strip()
    if obs_instr:
        return obs_instr
    return str(getattr(task_env, "task_name", "") or "complete the task").replace("_", " ")


def run_hierarchical_episode(
    TASK_ENV: Any,
    model_client: Any,
    runtime: HierarchicalAgentRuntime,
    *,
    goal_resolver: Callable[[Any, int, Mapping[str, Any]], str] | None = None,
    on_episode_end: Callable[[int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run a single-environment closed-loop hierarchical episode over a VLA server."""
    env_idx = int(getattr(TASK_ENV, "env_idx", 0) or 0)
    model_client.call(func_name="reset")
    initialized = False

    while not TASK_ENV.is_episode_end():
        obs = TASK_ENV.get_obs()
        if not initialized:
            goal = _resolve_goal(TASK_ENV, env_idx, obs, goal_resolver)
            runtime.reset(goal, episode_id=_default_episode_id(TASK_ENV, env_idx))
            initialized = True

        decision = runtime.step(obs)
        if decision.status == "rejected":
            print(f"[hierarchical] env{env_idx} planner step rejected (retrying): {decision.reason}", flush=True)
            continue
        if decision.status != "ready":
            if decision.status == "blocked":
                _mark_env_refused(TASK_ENV, env_idx, obs)
            print(
                f"[hierarchical] env{env_idx} stop ({decision.status}): "
                f"reason={decision.reason!r} evidence={decision.evidence!r}",
                flush=True,
            )
            break

        assert decision.instruction is not None
        if decision.reset_low_level:
            try:
                model_client.call(func_name="reset")
            except Exception as exc:
                print(f"[hierarchical] env{env_idx} low-level reset warning: {exc}", flush=True)
            print(
                f"[hierarchical] env{env_idx} switch subtask v{decision.version} "
                f"({decision.reason}): {decision.instruction!r}",
                flush=True,
            )
        elif decision.version == 1 and runtime.harness.memory.executed_chunks == 0:
            print(
                f"[hierarchical] env{env_idx} initial subtask ({decision.reason}): {decision.instruction!r}",
                flush=True,
            )

        _set_env_instruction(TASK_ENV, env_idx, obs, decision.instruction)
        model_client.call(func_name="update_obs", obs=obs)
        actions = model_client.call(func_name="get_action")
        validate_action_chunk(actions, TASK_ENV)

        horizon = len(actions)
        runtime.issue(horizon)
        executed = 0
        for action_idx, action in enumerate(actions):
            TASK_ENV.take_action(action)
            executed += 1
            if TASK_ENV.is_episode_end() or action_idx + 1 == horizon:
                break
            mid_obs = TASK_ENV.get_obs()
            _set_env_instruction(TASK_ENV, env_idx, mid_obs, decision.instruction)
            model_client.call(func_name="update_obs", obs=mid_obs)
        runtime.acknowledge(executed)

    summary = runtime.summary()
    if on_episode_end is not None:
        on_episode_end(env_idx, summary)
    return summary


def run_hierarchical_episode_batch(
    TASK_ENV: Any,
    model_client: Any,
    runtime_factory: Callable[[int], HierarchicalAgentRuntime],
    *,
    goal_resolver: Callable[[Any, int, Mapping[str, Any]], str] | None = None,
    on_episode_end: Callable[[int, dict[str, Any]], None] | None = None,
) -> dict[int, dict[str, Any]]:
    """Run closed-loop hierarchical control across 1 or more parallel environments."""
    model_client.call(func_name="reset")
    runtimes: dict[int, HierarchicalAgentRuntime] = {}
    stopped_envs: set[int] = set()

    while not TASK_ENV.is_episode_end():
        running_ids = [idx for idx in TASK_ENV.get_running_env_idx_list() if idx not in stopped_envs]
        if not running_ids:
            break

        obs_list = TASK_ENV.get_obs_batch(running_ids)
        ready_obs: list[dict[str, Any]] = []
        ready_ids: list[int] = []
        ready_instructions: dict[int, str] = {}
        need_reset = False

        for env_idx, obs in zip(running_ids, obs_list):
            if env_idx not in runtimes:
                rt = runtime_factory(env_idx)
                goal = _resolve_goal(TASK_ENV, env_idx, obs, goal_resolver)
                rt.reset(goal, episode_id=_default_episode_id(TASK_ENV, env_idx))
                runtimes[env_idx] = rt
            rt = runtimes[env_idx]

            decision = rt.step(obs)
            if decision.status == "rejected":
                print(
                    f"[hierarchical] env{env_idx} planner step rejected (retrying): {decision.reason}",
                    flush=True,
                )
                continue
            if decision.status != "ready":
                stopped_envs.add(env_idx)
                if decision.status == "blocked":
                    _mark_env_refused(TASK_ENV, env_idx, obs)
                print(
                    f"[hierarchical] env{env_idx} stop ({decision.status}): "
                    f"reason={decision.reason!r} evidence={decision.evidence!r}",
                    flush=True,
                )
                continue

            assert decision.instruction is not None
            if decision.reset_low_level:
                need_reset = True
                print(
                    f"[hierarchical] env{env_idx} switch subtask v{decision.version} "
                    f"({decision.reason}): {decision.instruction!r}",
                    flush=True,
                )
            elif decision.version == 1 and rt.harness.memory.executed_chunks == 0:
                print(
                    f"[hierarchical] env{env_idx} initial subtask ({decision.reason}): {decision.instruction!r}",
                    flush=True,
                )
            obs_copy = copy.deepcopy(obs)
            _set_env_instruction(TASK_ENV, env_idx, obs_copy, decision.instruction)
            ready_obs.append(obs_copy)
            ready_ids.append(env_idx)
            ready_instructions[env_idx] = decision.instruction

        if not ready_ids:
            # Either all remaining envs stopped or had a transient retryable rejection.
            if all(idx in stopped_envs for idx in TASK_ENV.get_running_env_idx_list()):
                break
            continue

        if need_reset:
            try:
                model_client.call(func_name="reset")
            except Exception as exc:
                print(f"[hierarchical] low-level reset warning: {exc}", flush=True)

        model_client.call(func_name="update_obs_batch", obs=ready_obs)
        actions = model_client.call(func_name="get_action_batch", obs=ready_ids)
        chunk_size = validate_action_batch(actions, len(ready_ids), TASK_ENV)

        for env_idx in ready_ids:
            runtimes[env_idx].issue(chunk_size)

        executed_counts = {env_idx: 0 for env_idx in ready_ids}
        active_ids = list(ready_ids)
        active_actions = list(actions)

        for action_idx in range(chunk_size):
            current_action_list = [env_actions[action_idx] for env_actions in active_actions]
            TASK_ENV.take_action_batch(current_action_list, active_ids)
            for env_idx in active_ids:
                executed_counts[env_idx] += 1

            if TASK_ENV.is_episode_end() or action_idx + 1 == chunk_size:
                break

            still_running = set(TASK_ENV.get_running_env_idx_list()) - stopped_envs
            keep = [i for i, env_idx in enumerate(active_ids) if env_idx in still_running]
            active_actions = [active_actions[i] for i in keep]
            active_ids = [active_ids[i] for i in keep]
            if not active_ids:
                break
            next_obs = TASK_ENV.get_obs_batch(active_ids)
            for env_idx, obs_item in zip(active_ids, next_obs):
                _set_env_instruction(TASK_ENV, env_idx, obs_item, ready_instructions[env_idx])
            model_client.call(func_name="update_obs_batch", obs=next_obs)

        for env_idx in ready_ids:
            runtimes[env_idx].acknowledge(executed_counts[env_idx])

    summaries = {env_idx: rt.summary() for env_idx, rt in runtimes.items()}
    if on_episode_end is not None:
        for env_idx, summary in summaries.items():
            on_episode_end(env_idx, summary)
    return summaries
