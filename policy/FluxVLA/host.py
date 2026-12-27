"""FluxVLA hierarchical policy host running inside the XPolicyLab WebSocket policy server.

Supports two high-level planning modes (``planner_mode``):
- ``freeform`` (default): high-level VLM directly emits free-form natural-language subtask
  instructions (or ``request_finish`` / ``blocked``) from camera observations with zero
  benchmark task-catalog priors, paired with upstream FluxVLA's ``OpenAIResponsesClient``
  and ``AgentHarness`` (visual-change stall detection, execution memory, switch debouncing).
- ``catalog`` (optional ablation): upstream FluxVLA closed-set ``OpenAISubtaskPlanner`` +
  ``TrainingSubtaskController`` backed by ``GroupSubtaskCatalog``.

Both modes forward the active subtask instruction to a low-level XPolicyLab VLA server
(e.g. ``Pi_05`` over WebSocket) and export RoboSafeJanus-compatible ``llm_transcript.json``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from typing import Any

from .catalog_builder import GroupSubtaskCatalog
from .fluxvla_loader import FluxVlaModules, load_fluxvla_modules
from .freeform_planner import (
    DynamicSubtaskCatalog,
    FreeformSubtaskController,
    FreeformSubtaskPlanner,
)
from .protocol import STATUS_KEY, extract_planner_images
from .vla_backend import WsVlaBackend


def _env_str(name: str, default: str = "") -> str:
    val = os.environ.get(name)
    return val.strip() if val is not None and val.strip() != "" else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return bool(default)
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw.strip()) if raw is not None and raw.strip() != "" else int(default)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw.strip()) if raw is not None and raw.strip() != "" else float(default)


@dataclass
class FluxVlaSettings:
    api_base: str
    api_key_env: str
    model: str
    reasoning_effort: str | None
    max_output_tokens: int
    request_timeout: float
    max_retries: int
    retry_backoff: float
    image_keys: tuple[str, ...]
    image_detail: str
    max_image_size: int
    planner_mode: str
    completion_mode: str
    use_harness: bool
    replan_every_chunks: int
    max_episode_chunks: int
    max_control_replans: int
    max_episode_control_replans: int
    min_subtask_chunks: int
    switch_confirmations: int
    max_hold_chunks: int
    no_change_patience: int
    max_stall_replans: int
    stop_on_stall: bool
    keyframe_interval_chunks: int
    observer_threshold: float
    observer_thumbnail_size: int
    include_risky_candidates: bool
    completion_guidance: str
    vla_url: str
    execute_horizon: int
    reset_vla_on_subtask_switch: bool
    vla_connect_timeout_s: float
    vla_request_timeout_s: float
    fluxvla_src_dir: str
    bench_root: str
    task_name: str

    @classmethod
    def from_deploy_cfg(cls, cfg: dict[str, Any]) -> FluxVlaSettings:
        api_base = _env_str(
            "FLUXVLA_API_BASE",
            _env_str("OPENAI_BASE_URL", str(cfg.get("api_base") or "https://api.openai.com/v1")),
        )
        api_key_env = _env_str(
            "FLUXVLA_API_KEY_ENV",
            _env_str("OPENAI_API_KEY_ENV", str(cfg.get("api_key_env") or "OPENAI_API_KEY")),
        )
        # Allow FLUXVLA_API_KEY or ARK_API_KEY as fallback if the primary env var isn't populated.
        if not os.environ.get(api_key_env):
            for fallback_env in ("FLUXVLA_API_KEY", "OPENAI_API_KEY", "ARK_API_KEY"):
                if os.environ.get(fallback_env):
                    api_key_env = fallback_env
                    break

        model = _env_str(
            "FLUXVLA_PLANNER_MODEL",
            _env_str("OPENAI_PLANNER_MODEL", str(cfg.get("model") or "gpt-6-astra")),
        )
        raw_effort = os.environ.get("FLUXVLA_REASONING_EFFORT")
        if raw_effort is None:
            effort = cfg.get("reasoning_effort", "low")
        else:
            effort = raw_effort.strip()
        reasoning_effort = None if not effort or str(effort).lower() in ("none", "off", "default") else str(effort)

        raw_keys = cfg.get("image_keys") or ("cam_high", "cam_left_wrist", "cam_right_wrist")
        image_keys = tuple(str(k) for k in raw_keys)

        planner_mode = _env_str(
            "FLUXVLA_PLANNER_MODE", str(cfg.get("planner_mode") or "freeform")
        ).lower()
        if planner_mode not in ("freeform", "catalog"):
            raise ValueError(
                f"Invalid FluxVLA planner_mode={planner_mode!r}; expected 'freeform' or 'catalog'"
            )

        return cls(
            api_base=api_base,
            api_key_env=api_key_env,
            model=model,
            reasoning_effort=reasoning_effort,
            max_output_tokens=_env_int("FLUXVLA_MAX_OUTPUT_TOKENS", int(cfg.get("max_output_tokens", 4096))),
            request_timeout=_env_float("FLUXVLA_REQUEST_TIMEOUT", float(cfg.get("request_timeout", 120.0))),
            max_retries=_env_int("FLUXVLA_MAX_RETRIES", int(cfg.get("max_retries", 1))),
            retry_backoff=float(cfg.get("retry_backoff", 0.5)),
            image_keys=image_keys,
            image_detail=str(cfg.get("image_detail") or "high"),
            max_image_size=int(cfg.get("max_image_size", 640)),
            planner_mode=planner_mode,
            completion_mode=str(cfg.get("completion_mode") or "agent"),
            use_harness=_env_bool("FLUXVLA_USE_HARNESS", bool(cfg.get("use_harness", True))),
            replan_every_chunks=_env_int("FLUXVLA_REPLAN_EVERY_CHUNKS", int(cfg.get("replan_every_chunks", 1))),
            max_episode_chunks=_env_int("FLUXVLA_MAX_EPISODE_CHUNKS", int(cfg.get("max_episode_chunks", 120))),
            max_control_replans=int(cfg.get("max_control_replans", 0)),
            max_episode_control_replans=int(cfg.get("max_episode_control_replans", 12)),
            min_subtask_chunks=int(cfg.get("min_subtask_chunks", 2)),
            switch_confirmations=int(cfg.get("switch_confirmations", 2)),
            max_hold_chunks=int(cfg.get("max_hold_chunks", 8)),
            no_change_patience=int(cfg.get("no_change_patience", 4)),
            max_stall_replans=int(cfg.get("max_stall_replans", 2)),
            stop_on_stall=bool(cfg.get("stop_on_stall", False)),
            keyframe_interval_chunks=int(cfg.get("keyframe_interval_chunks", 8)),
            observer_threshold=float(cfg.get("observer_threshold", 0.01)),
            observer_thumbnail_size=int(cfg.get("observer_thumbnail_size", 32)),
            include_risky_candidates=_env_bool(
                "FLUXVLA_INCLUDE_RISKY_CANDIDATES", bool(cfg.get("include_risky_candidates", False))
            ),
            completion_guidance=_env_str("FLUXVLA_COMPLETION_GUIDANCE", str(cfg.get("completion_guidance") or "")),
            vla_url=_env_str("FLUXVLA_VLA_URL", str(cfg.get("vla_url") or "")),
            execute_horizon=_env_int("FLUXVLA_EXECUTE_HORIZON", int(cfg.get("execute_horizon", 0))),
            reset_vla_on_subtask_switch=_env_bool(
                "FLUXVLA_RESET_VLA_ON_SWITCH", bool(cfg.get("reset_vla_on_subtask_switch", True))
            ),
            vla_connect_timeout_s=float(cfg.get("vla_connect_timeout_s", 30.0)),
            vla_request_timeout_s=float(cfg.get("vla_request_timeout_s", 120.0)),
            fluxvla_src_dir=_env_str("FLUXVLA_SRC_DIR", str(cfg.get("fluxvla_src_dir") or "")),
            bench_root=str(cfg.get("bench_root") or Path(__file__).resolve().parents[3]),
            task_name=str(cfg.get("task_name") or ""),
        )


class _HarnessAgentPlanner:
    """Adapts upstream FluxVLA ``OpenAISubtaskPlanner`` + ``AgentHarness`` for ``completion_mode='agent'``.

    Upstream ``AgentHarness.choose`` assumes ``completion_mode='disabled'`` (forbidding ``blocked``
    and ``request_finish``). Here we preserve ``AgentHarness``'s execution memory, visual-change
    stall detection, and candidate-switch debouncing for regular skills while letting ``blocked``
    and ``request_finish`` (with ``evidence``) pass straight through to ``TrainingSubtaskController``
    so safety refusals and visual task completion act immediately.
    """

    def __init__(
        self,
        planner: Any,
        *,
        validate_choice_fn: Any,
        harness: Any | None,
        completion_mode: str,
    ):
        self.planner = planner
        self.validate_choice = validate_choice_fn
        self.harness = harness
        self.completion_mode = completion_mode
        self.last_call_record: dict[str, Any] | None = None

    def reset(self) -> None:
        self.planner.reset()
        self.last_call_record = None

    def choose(self, **request: Any) -> dict[str, Any]:
        agent_mode = self.completion_mode == "agent"
        candidates = request.get("candidates") or []
        choices = [c["choice"] for c in candidates]
        by_id = {c["choice"]: c.get("instruction", "") for c in candidates}

        if self.harness is not None:
            active = self.harness.active["choice"] if self.harness.active else None
            stall_replan = (
                self.harness.stalled and self.harness.stall_replans < self.harness.max_stall_replans
            )
            if (
                active in choices
                and self.harness.active_chunks < self.harness.min_subtask_chunks
                and not stall_replan
            ):
                held = self.harness._select(active, active, "minimum_execution_hold")
                if agent_mode:
                    held["evidence"] = (
                        f"Holding active subtask '{by_id.get(active, active)}' "
                        f"(min_subtask_chunks={self.harness.min_subtask_chunks})."
                    )
                self.last_call_record = {
                    "invoked_api": False,
                    "choice": active,
                    "proposed_choice": active,
                    "instruction": by_id.get(active, ""),
                    "evidence": held.get("evidence", ""),
                    "selection_reason": "minimum_execution_hold",
                    "latency_s": 0.0,
                }
                return held

            feedback = copy.deepcopy(request.get("feedback") or {})
            feedback["agent_memory"] = self.harness.context()
            request = dict(request, feedback=feedback)

        t0 = time.monotonic()
        output = self.planner.choose(**request)
        latency_s = time.monotonic() - t0
        allowed = [*choices, "blocked", "request_finish"] if agent_mode else choices
        choice = self.validate_choice(output, allowed, with_evidence=agent_mode)
        evidence = str(output.get("evidence") or "") if isinstance(output, dict) else ""

        if self.harness is not None:
            self.harness.planner_calls += 1
            stall_replan = (
                self.harness.stalled and self.harness.stall_replans < self.harness.max_stall_replans
            )
            if stall_replan:
                self.harness.stall_replans += 1

            # Safety refusal or visual completion bypasses switch debouncing immediately.
            if choice in ("blocked", "request_finish"):
                self.harness.proposed = None
                self.harness.proposal_count = 0
                self.harness.memory.record(
                    "agent_terminal_decision", choice=choice, evidence=evidence[:512]
                )
                self.last_call_record = {
                    "invoked_api": True,
                    "choice": choice,
                    "proposed_choice": choice,
                    "instruction": "",
                    "evidence": evidence,
                    "selection_reason": f"agent_{choice}",
                    "latency_s": round(latency_s, 3),
                }
                res = {"choice": choice}
                if agent_mode:
                    res["evidence"] = evidence
                return res

            active = self.harness.active["choice"] if self.harness.active else None
            if choice == active:
                self.harness.proposed, self.harness.proposal_count = None, 0
                selected = self.harness._select(choice, choice, "continue_candidate")
                sel_reason = "continue_candidate"
            elif (
                active not in choices
                or stall_replan
                or self.harness.active_chunks >= self.harness.max_hold_chunks
            ):
                self.harness.proposed, self.harness.proposal_count = None, 0
                selected = self.harness._select(choice, choice, "accepted_replan")
                sel_reason = "accepted_replan"
            else:
                if self.harness.proposed != choice:
                    self.harness.proposed, self.harness.proposal_count = choice, 0
                    self.harness.last_vote_execution = -1
                if self.harness.memory.executed_chunks > self.harness.last_vote_execution:
                    self.harness.proposal_count += 1
                    self.harness.last_vote_execution = self.harness.memory.executed_chunks
                if self.harness.proposal_count >= self.harness.switch_confirmations:
                    self.harness.proposed, self.harness.proposal_count = None, 0
                    selected = self.harness._select(choice, choice, "confirmed_switch")
                    sel_reason = "confirmed_switch"
                else:
                    selected = self.harness._select(active, choice, "awaiting_switch_confirmation")
                    sel_reason = "awaiting_switch_confirmation"

            final_choice = selected["choice"]
            if agent_mode:
                selected["evidence"] = evidence
            self.last_call_record = {
                "invoked_api": True,
                "choice": final_choice,
                "proposed_choice": choice,
                "instruction": by_id.get(final_choice, ""),
                "evidence": evidence,
                "selection_reason": sel_reason,
                "latency_s": round(latency_s, 3),
            }
            return selected

        self.last_call_record = {
            "invoked_api": True,
            "choice": choice,
            "proposed_choice": choice,
            "instruction": by_id.get(choice, ""),
            "evidence": evidence,
            "selection_reason": "direct_planner",
            "latency_s": round(latency_s, 3),
        }
        res = {"choice": choice}
        if agent_mode:
            res["evidence"] = evidence
        return res


class FluxVlaPolicyHost:
    """Stateful per-episode FluxVLA hierarchical controller + low-level VLA forwarder."""

    def __init__(
        self,
        deploy_cfg: dict[str, Any],
        *,
        modules: FluxVlaModules | None = None,
        planner: Any | None = None,
        vla_backend: Any | None = None,
        catalog: Any | None = None,
    ):
        self.deploy_cfg = dict(deploy_cfg)
        self.settings = FluxVlaSettings.from_deploy_cfg(self.deploy_cfg)
        self._modules = modules or load_fluxvla_modules(self.settings.fluxvla_src_dir or None)
        self._injected_planner = planner
        self._injected_catalog = catalog
        self._vla = vla_backend or WsVlaBackend(
            self.settings.vla_url,
            connect_timeout_s=self.settings.vla_connect_timeout_s,
            request_timeout_s=self.settings.vla_request_timeout_s,
            ws_ping_interval_s=float(self.deploy_cfg.get("ws_ping_interval_s", 20.0)),
            ws_ping_timeout_s=float(self.deploy_cfg.get("ws_ping_timeout_s", 60.0)),
        )

        self._planner_raw: Any | None = None
        self._harness: Any | None = None
        self._planner_wrapper: _HarnessAgentPlanner | None = None
        self._catalog: Any | None = None
        self._controller: Any | None = None

        self._episode_started = False
        self._obs_id = 0
        self._policy_step = 0
        self._pending_version: int | None = None
        self._last_obs: dict[str, Any] | None = None
        self._info: dict[str, Any] = {}
        self._instruction = ""
        self._llm_calls = 0
        self._turns: list[dict[str, Any]] = []
        self._cur_turn: dict[str, Any] | None = None
        self._s2_trace: list[dict[str, Any]] = []
        self._pending_s2_trace: list[dict[str, Any]] = []
        self._termination_reason: str | None = None
        self._stop_detail: str | None = None
        self._failure_kind: str | None = None
        self._error_message: str | None = None
        self._transcript_written = False

    def _build_planner(self) -> Any:
        if self._injected_planner is not None:
            return self._injected_planner
        s = self.settings
        if s.planner_mode == "freeform":
            client_cls = self._modules.OpenAIResponsesClient
            if client_cls is None:
                raise RuntimeError(
                    "FluxVlaModules.OpenAIResponsesClient is unavailable; update fluxvla_loader or FluxVLA checkout."
                )
            client = client_cls(
                model=s.model,
                base_url=s.api_base,
                api_key_env=s.api_key_env,
                reasoning_effort=s.reasoning_effort,
                max_output_tokens=s.max_output_tokens,
                request_timeout=s.request_timeout,
                max_retries=s.max_retries,
                retry_backoff=s.retry_backoff,
                image_keys=list(s.image_keys),
                image_detail=s.image_detail,
                max_image_size=s.max_image_size,
            )
            return FreeformSubtaskPlanner(
                client=client,
                image_keys=s.image_keys,
                camera_filter_fn=self._modules.planner_camera_observation,
            )
        return self._modules.OpenAISubtaskPlanner(
            completion_mode=s.completion_mode,
            allow_request_finish=(s.completion_mode != "disabled"),
            model=s.model,
            base_url=s.api_base,
            api_key_env=s.api_key_env,
            reasoning_effort=s.reasoning_effort,
            max_output_tokens=s.max_output_tokens,
            request_timeout=s.request_timeout,
            max_retries=s.max_retries,
            retry_backoff=s.retry_backoff,
            image_keys=list(s.image_keys),
            image_detail=s.image_detail,
            max_image_size=s.max_image_size,
        )

    def _build_episode_components(self, task_name: str, goal: str) -> None:
        s = self.settings
        if self._planner_raw is None:
            self._planner_raw = self._build_planner()

        if s.use_harness:
            self._harness = self._modules.AgentHarness(
                image_keys=list(s.image_keys),
                min_subtask_chunks=s.min_subtask_chunks,
                switch_confirmations=s.switch_confirmations,
                max_hold_chunks=s.max_hold_chunks,
                no_change_patience=s.no_change_patience,
                max_stall_replans=s.max_stall_replans,
                stop_on_stall=s.stop_on_stall,
                keyframe_interval_chunks=s.keyframe_interval_chunks,
                observer={"threshold": s.observer_threshold, "thumbnail_size": s.observer_thumbnail_size},
            )
            self._harness.reset(goal)
        else:
            self._harness = None

        if s.planner_mode == "freeform":
            self._catalog = (
                self._injected_catalog if self._injected_catalog is not None else DynamicSubtaskCatalog()
            )
            self._planner_wrapper = None
            self._controller = FreeformSubtaskController(
                planner=self._planner_raw,
                harness=self._harness,
                catalog=self._catalog,
                replan_every_chunks=s.replan_every_chunks,
                max_episode_chunks=s.max_episode_chunks,
                completion_guidance=s.completion_guidance,
            )
            self._controller.reset(goal)
            self._episode_started = True
            return

        if self._injected_catalog is not None:
            self._catalog = self._injected_catalog
        else:
            self._catalog = GroupSubtaskCatalog(
                task_name=task_name or s.task_name,
                candidate_cls=self._modules.TrainingSubtaskCandidate,
                bench_root=s.bench_root,
                include_risky=s.include_risky_candidates,
            )

        self._planner_wrapper = _HarnessAgentPlanner(
            self._planner_raw,
            validate_choice_fn=self._modules.validate_choice,
            harness=self._harness,
            completion_mode=s.completion_mode,
        )
        self._controller = self._modules.TrainingSubtaskController(
            catalog=self._catalog,
            planner=self._planner_wrapper,
            monitor=None,
            goal_conditions=None,
            stable_observations=1,
            max_rejections=1,
            replan_every_chunks=s.replan_every_chunks,
            max_episode_chunks=s.max_episode_chunks,
            max_control_replans=s.max_control_replans,
            max_episode_control_replans=s.max_episode_control_replans,
            completion_guidance=s.completion_guidance,
            completion_mode=s.completion_mode,
            planner_image_keys=list(s.image_keys),
        )
        self._controller.reset(goal)
        self._episode_started = True

    def reset(self) -> None:
        self._episode_started = False
        self._obs_id = 0
        self._policy_step = 0
        self._pending_version = None
        self._last_obs = None
        self._info = {}
        self._instruction = ""
        self._llm_calls = 0
        self._turns = []
        self._cur_turn = None
        self._s2_trace = []
        self._pending_s2_trace = []
        self._termination_reason = None
        self._stop_detail = None
        self._failure_kind = None
        self._error_message = None
        self._transcript_written = False
        if self._vla is not None:
            self._vla.reset()

    def update_obs(self, obs: dict[str, Any]) -> None:
        self._last_obs = obs
        extra = obs.get("additional_info") if isinstance(obs, dict) else None
        status = extra.get(STATUS_KEY) if isinstance(extra, dict) else None
        if isinstance(status, dict):
            self._info.update(status)
            executed_last = int(status.get("executed_steps_last_chunk") or 0)
            if executed_last > 0 and self._pending_version is not None and self._controller is not None:
                self._controller.record_dispatch(self._pending_version)
                if self._harness is not None:
                    self._harness.acknowledge(executed_last)
                self._pending_version = None
                self._finalize_current_turn(env_step_end=status.get("step"), outcome="executed")

        goal = str(obs.get("instruction") or "").strip() if isinstance(obs, dict) else ""
        if goal:
            self._instruction = goal

        if not self._episode_started:
            task_name = str(self._info.get("task_name") or self.settings.task_name or "")
            self._build_episode_components(task_name=task_name, goal=self._instruction or task_name or "Complete task")

    def _stop_payload(self, status: str, reason: str, detail: str = "") -> list[dict[str, Any]]:
        return [
            {
                STATUS_KEY: "stop",
                "status": status,
                "reason": reason,
                "detail": detail,
            }
        ]

    def get_action(self) -> Any:
        if self._last_obs is None or self._controller is None:
            raise RuntimeError("FluxVlaPolicyHost.update_obs() must be called before get_action()")

        step = self._info.get("step")
        self._obs_id += 1
        self._policy_step += 1

        try:
            planner_obs = extract_planner_images(self._last_obs, self.settings.image_keys)
        except Exception as exc:
            self._termination_reason = "policy_error"
            self._failure_kind = type(exc).__name__
            self._error_message = str(exc)
            self._stop_detail = str(exc)
            self._record_failed_turn(self._policy_step, step, "policy_error", str(exc))
            return self._stop_payload("failed", "policy_error", str(exc))

        if self._harness is not None:
            self._harness.observe(planner_obs, self._obs_id)
            if self._harness.should_stop:
                event = self._controller.finish("failed", "harness_no_observed_change")
                self._harness.memory.record("stopped", reason=event["reason"])
                self._termination_reason = "stall"
                self._stop_detail = "AgentHarness stopped after repeated visual stalls"
                self._record_failed_turn(self._policy_step, step, "stall", self._stop_detail)
                return self._stop_payload("failed", "stall", self._stop_detail)

        if self._planner_wrapper is not None:
            self._planner_wrapper.last_call_record = None

        try:
            event = self._controller.step(planner_obs, self._obs_id)
        except Exception as exc:
            self._termination_reason = "policy_error"
            self._failure_kind = type(exc).__name__
            self._error_message = str(exc)
            self._stop_detail = str(exc)
            self._record_failed_turn(self._policy_step, step, "policy_error", str(exc))
            return self._stop_payload("failed", "policy_error", str(exc))

        if self._planner_wrapper is not None:
            call_rec = self._planner_wrapper.last_call_record
        else:
            call_rec = getattr(self._controller, "last_call_record", None)
        if call_rec and call_rec.get("invoked_api"):
            self._llm_calls += 1

        status = event.get("status")
        decision = event.get("decision") or {}

        if status != "ready":
            evidence = ""
            if call_rec and call_rec.get("evidence"):
                evidence = str(call_rec["evidence"])
            elif isinstance(self._controller.completion_decision, dict):
                evidence = str(self._controller.completion_decision.get("evidence") or "")

            if status == "blocked":
                self._termination_reason = "give_up"
                tool_name = "blocked"
            elif status in ("completed", "succeeded"):
                self._termination_reason = "finish"
                tool_name = "request_finish"
            else:
                self._termination_reason = str(status or "stopped")
                tool_name = str(status or "stopped")

            self._stop_detail = evidence or str(event.get("reason") or status)
            stop_turn = {
                "policy_step": self._policy_step,
                "execution": {"env_step_start": step, "env_step_end": step, "stopped_early": True},
                "decision": {"plan_status": status, "reason": event.get("reason")},
                "llm_calls": [
                    {
                        "tool": tool_name,
                        "arguments": {"note": f"{tool_name}: {self._stop_detail[:120]}", "reason": self._stop_detail},
                        "reasoning": "",
                        "content": self._stop_detail,
                        "accepted": status in ("blocked", "completed", "succeeded"),
                        "validation_error": None if status in ("blocked", "completed", "succeeded") else self._stop_detail,
                        "tool_result": f"episode stopped ({status})",
                        "latency_s": call_rec.get("latency_s") if call_rec else None,
                    }
                ],
            }
            self._turns.append(stop_turn)
            self._emit_s2_turn(stop_turn)
            return self._stop_payload(str(status), str(event.get("reason") or status), self._stop_detail)

        subtask_instruction = str(event.get("instruction") or "")
        if self.settings.reset_vla_on_subtask_switch and decision.get("decision") == "execute":
            self._vla.reset()

        try:
            actions = self._vla.infer(
                self._last_obs, subtask_instruction, execute_horizon=self.settings.execute_horizon
            )
        except Exception as exc:
            self._termination_reason = "policy_error"
            self._failure_kind = type(exc).__name__
            self._error_message = str(exc)
            self._stop_detail = f"Downstream VLA inference failed: {exc}"
            self._record_failed_turn(self._policy_step, step, "vla_error", self._stop_detail)
            return self._stop_payload("failed", "vla_error", self._stop_detail)

        chunk_len = len(actions) if hasattr(actions, "__len__") else 1
        self._pending_version = self._controller.version
        if self._harness is not None and self._controller.active is not None:
            self._harness.issue(
                self._controller.active.describe(),
                self._controller.version,
                chunk_len,
                self._obs_id,
            )

        evidence = str(call_rec.get("evidence") or "") if call_rec else ""
        sel_reason = str(call_rec.get("selection_reason") or decision.get("decision") or "execute") if call_rec else "reuse_active"
        choice_id = (
            self._controller.active.choice if self._controller.active is not None else (call_rec or {}).get("choice", "")
        )
        is_freeform = self.settings.planner_mode == "freeform"
        tool_name = "issue_subtask" if is_freeform else "select_subtask"
        call_args: dict[str, Any] = {
            "note": f"[{choice_id}] {subtask_instruction}" if choice_id else subtask_instruction,
            "choice": choice_id,
            "subtask": subtask_instruction,
            "selection_reason": sel_reason,
        }
        proposed_instr = str((call_rec or {}).get("proposed_instruction") or "")
        if proposed_instr and proposed_instr != subtask_instruction:
            call_args["proposed_subtask"] = proposed_instr
        self._cur_turn = {
            "policy_step": self._policy_step,
            "execution": {"env_step_start": step, "env_step_end": step, "stopped_early": False},
            "decision": {
                "plan_status": "replan" if sel_reason in ("accepted_replan", "confirmed_switch") else "pending",
                "choice": choice_id,
                "subtask": subtask_instruction,
                "selection_reason": sel_reason,
            },
            "llm_calls": [
                {
                    "tool": tool_name,
                    "arguments": call_args,
                    "reasoning": "",
                    "content": evidence,
                    "accepted": True,
                    "validation_error": None,
                    "tool_result": f"dispatched {chunk_len} steps to low-level VLA",
                    "latency_s": call_rec.get("latency_s") if call_rec else 0.0,
                }
            ],
        }
        self._emit_s2_turn(self._cur_turn)
        return actions

    def _emit_s2_turn(self, turn: dict[str, Any]) -> None:
        try:
            from client_server.ws.s2_trace import turns_to_s2_trace
        except ImportError:
            from XPolicyLab.client_server.ws.s2_trace import turns_to_s2_trace

        events = turns_to_s2_trace(
            [turn],
            policy="FluxVLA",
            framework="hierarchical",
            model=self.settings.model,
        )
        if events:
            self._s2_trace.extend(events)
            self._pending_s2_trace.extend(events)

    def pop_step_meta(self) -> dict[str, Any] | None:
        if not self._pending_s2_trace:
            return None
        events = list(self._pending_s2_trace)
        self._pending_s2_trace.clear()
        return {"s2_trace": events}

    def _record_failed_turn(self, policy_step: int, step: int | None, reason: str, message: str) -> None:
        turn = {
            "policy_step": policy_step,
            "execution": {"env_step_start": step, "env_step_end": step, "stopped_early": True},
            "decision": {"plan_status": reason},
            "llm_calls": [
                {
                    "tool": reason,
                    "arguments": {"note": reason},
                    "reasoning": "",
                    "content": "",
                    "accepted": False,
                    "validation_error": message[:600],
                    "tool_result": f"episode stopped ({reason})",
                    "latency_s": None,
                }
            ],
        }
        self._turns.append(turn)
        self._emit_s2_turn(turn)

    def _finalize_current_turn(self, *, env_step_end: int | None, outcome: str | None) -> None:
        turn = self._cur_turn
        if turn is None:
            return
        turn["execution"]["env_step_end"] = env_step_end
        turn["execution"]["stopped_early"] = outcome in ("stopped", "stall", "error")
        turn["decision"]["plan_status"] = outcome or "unknown"
        self._turns.append(turn)
        self._cur_turn = None

    def on_trial_end(self, result: dict[str, Any] | None = None) -> bool:
        verdict = dict(result) if isinstance(result, dict) else {}
        if verdict:
            self._info.update(verdict)
        if self._cur_turn is not None:
            self._finalize_current_turn(
                env_step_end=verdict.get("step", self._info.get("step")),
                outcome=self._termination_reason or "episode_end",
            )
        self._export_transcript(verdict)
        return True

    def _export_transcript(self, verdict: dict[str, Any]) -> None:
        if self._transcript_written:
            return
        trace_dir = self._info.get("llm_trace_dir")
        run_id = self._info.get("run_id")
        layout = self._info.get("layout")
        if not trace_dir or not run_id or layout is None:
            return
        flat_calls = [c for t in self._turns for c in (t.get("llm_calls") or [])]
        is_freeform = self.settings.planner_mode == "freeform"
        catalog_entries = (
            self._catalog.describe_entries()
            if self._catalog is not None and hasattr(self._catalog, "describe_entries")
            else []
        )
        payload: dict[str, Any] = {
            "policy": "FluxVLA",
            "framework": "hierarchical",
            "planner_mode": self.settings.planner_mode,
            "model": self.settings.model,
            "api_base": self.settings.api_base,
            "vla_url": self.settings.vla_url,
            "task": verdict.get("task_name") or self._info.get("task_name") or self.settings.task_name,
            "group": None if is_freeform else getattr(self._catalog, "group_name", None),
            "instruction": self._instruction,
            "candidates": [] if is_freeform else catalog_entries,
            "generated_subtasks": catalog_entries if is_freeform else [],
            "layout_id": int(layout),
            "llm_calls": self._llm_calls,
            "termination_reason": self._termination_reason,
            "stop_detail": self._stop_detail,
            "failure_kind": self._failure_kind,
            "error_message": self._error_message,
            "harness": self._harness.snapshot() if self._harness is not None else None,
            "success": verdict.get("success"),
            "turns": self._turns,
            "transcript": flat_calls,
            "s2_trace": self._s2_trace,
        }
        for env_key, field in (
            ("FLUXVLA_RESOLVED_VLA_POLICY", "vla_policy"),
            ("FLUXVLA_RESOLVED_VLA_CKPT", "vla_ckpt"),
            ("FLUXVLA_RESOLVED_VLA_SOURCE_KEY", "vla_source_key"),
            ("FLUXVLA_RESOLVED_VLA_ACTION_TYPE", "vla_action_type"),
        ):
            val = _env_str(env_key)
            if val:
                payload[field] = val
        try:
            dst = Path(str(trace_dir)) / str(run_id) / f"layout-{int(layout)}" / "llm_transcript.json"
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, dst)
            self._transcript_written = True
        except Exception as exc:  # noqa: BLE001
            print(f"[FluxVLA] failed to export RoboSafeJanus transcript: {type(exc).__name__}: {exc}", flush=True)
