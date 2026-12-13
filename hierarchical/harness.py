"""Bounded scheduling, debouncing, and stall handling around an open-vocab planner.

Aligned with FluxVLA's AgentHarness:
- Minimum execution hold (``min_subtask_chunks``) avoids unnecessary API calls
  and rapid instruction oscillation right after switching.
- Switch confirmation (``switch_confirmations``) requires repeated post-execution
  observations before accepting a different subtask instruction, bypassed after
  ``max_hold_chunks`` or on a visual stall replan.
- Planner ``blocked`` decisions bypass debouncing immediately so the robot stops
  without issuing another action chunk when the planner reports it cannot progress.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
from typing import Any

import numpy as np

from .config import HarnessConfig
from .memory import EpisodeMemory, normalize_instruction_key
from .observer import VisualChangeObserver


class AgentHarness:
    """Remember execution and debounce open-vocabulary subtask transitions."""

    def __init__(self, image_keys: Sequence[str], config: HarnessConfig | None = None) -> None:
        cfg = config or HarnessConfig()
        self.config = cfg
        self.min_subtask_chunks = cfg.min_subtask_chunks
        self.switch_confirmations = cfg.switch_confirmations
        self.finish_confirmations = cfg.finish_confirmations
        self.max_hold_chunks = cfg.max_hold_chunks
        self.no_change_patience = cfg.no_change_patience
        self.max_stall_replans = cfg.max_stall_replans
        self.stop_on_stall = cfg.stop_on_stall
        self.keyframe_interval_chunks = cfg.keyframe_interval_chunks
        self.observer = VisualChangeObserver(
            image_keys,
            threshold=cfg.observer.threshold,
            thumbnail_size=cfg.observer.thumbnail_size,
        )
        self.memory = EpisodeMemory(
            recent_events=cfg.memory.recent_events,
            summary_subtasks=cfg.memory.summary_subtasks,
            recent_keyframes=cfg.memory.recent_keyframes,
            saved_keyframes=cfg.memory.saved_keyframes,
            trace_dir=cfg.memory.trace_dir,
            trace_fsync=cfg.memory.trace_fsync,
        )
        self.reset("")

    def reset(self, goal: str, *, episode_id: str | None = None) -> None:
        self.memory.reset(goal, episode_id=episode_id)
        self.observer.reset()
        self.active_instruction: str | None = None
        self.active_key: str | None = None
        self.active_chunks = 0
        self.proposed_token: str | None = None
        self.proposal_count = 0
        self.last_vote_execution = -1
        self.no_change_chunks = 0
        self.stall_replans = 0
        self.planner_calls = 0
        self.last_observed_execution = 0
        self.last_keyframe_chunk = 0
        self.last_selection: dict[str, Any] | None = None

    @property
    def stalled(self) -> bool:
        return self.no_change_chunks >= self.no_change_patience

    @property
    def should_stop(self) -> bool:
        return (
            self.stop_on_stall
            and self.stalled
            and self.stall_replans >= self.max_stall_replans
        )

    def observe(self, camera_images: Mapping[str, np.ndarray], observation_id: int) -> dict[str, Any]:
        if type(observation_id) is not int or observation_id <= self.memory.last_observation_id:
            raise ValueError(
                f"Harness observation_id must strictly increase: got {observation_id}, "
                f"last={self.memory.last_observation_id}"
            )
        executed = self.memory.executed_chunks > self.last_observed_execution
        evidence = self.observer.observe(camera_images, observation_id, executed=executed)
        if evidence["state"] == "no_observed_change":
            self.no_change_chunks += 1
        elif evidence["state"] == "changed":
            self.no_change_chunks = 0
            self.stall_replans = 0
        self.last_observed_execution = self.memory.executed_chunks
        self.memory.last_observation_id = observation_id
        self.memory.last_observation = evidence
        self.memory.record("observation", observation_id=observation_id, **evidence)
        if (
            not self.memory.keyframes
            or self.memory.executed_chunks - self.last_keyframe_chunk >= self.keyframe_interval_chunks
        ):
            self.capture()
        return evidence

    def capture(self) -> None:
        if (
            self.memory.keyframes
            and self.memory.keyframes[-1]["observation_id"] == self.memory.last_observation_id
        ):
            return
        self.memory.capture(self.observer.images, self.memory.last_observation_id)
        self.last_keyframe_chunk = self.memory.executed_chunks

    def context(self) -> dict[str, Any]:
        return {
            "memory": self.memory.context(),
            "active_instruction": self.active_instruction,
            "active_executed_chunks": self.active_chunks,
            "no_change_chunks": self.no_change_chunks,
            "stall_replans": self.stall_replans,
            "stall_replan_budget": self.max_stall_replans,
            "semantic_progress": "unknown",
        }

    def _bump_vote(self, token: str) -> int:
        if self.proposed_token != token:
            self.proposed_token = token
            self.proposal_count = 0
            self.last_vote_execution = -1
        if self.memory.executed_chunks > self.last_vote_execution:
            self.proposal_count += 1
            self.last_vote_execution = self.memory.executed_chunks
        return self.proposal_count

    def _clear_vote(self) -> None:
        self.proposed_token = None
        self.proposal_count = 0
        self.last_vote_execution = -1

    def _record_selection(
        self,
        *,
        decision: str,
        instruction: str,
        proposed_decision: str,
        proposed_instruction: str,
        evidence: str,
        reason: str,
    ) -> dict[str, str]:
        self.last_selection = {
            "decision": decision,
            "instruction": instruction,
            "proposed_decision": proposed_decision,
            "proposed_instruction": proposed_instruction,
            "evidence": evidence,
            "reason": reason,
            "confirmation_count": self.proposal_count,
        }
        self.memory.record("planner_decision", **self.last_selection)
        return {
            "decision": decision,
            "instruction": instruction,
            "evidence": evidence,
            "selection_reason": reason,
        }

    def choose(self, planner: Any, **request: Any) -> dict[str, str]:
        stall_replan = self.stalled and self.stall_replans < self.max_stall_replans
        if (
            self.active_instruction is not None
            and self.active_chunks < self.min_subtask_chunks
            and not stall_replan
        ):
            return self._record_selection(
                decision="execute",
                instruction=self.active_instruction,
                proposed_decision="execute",
                proposed_instruction=self.active_instruction,
                evidence="Holding active subtask during minimum execution window.",
                reason="minimum_execution_hold",
            )

        feedback = copy.deepcopy(request.get("feedback") or {})
        feedback["agent_memory"] = self.context()
        call_request = dict(request, feedback=feedback)
        output = planner.choose(**call_request)
        self.planner_calls += 1
        if stall_replan:
            self.stall_replans += 1

        proposed_decision = output["decision"]
        proposed_instruction = output["instruction"]
        evidence = output["evidence"]

        # Blocked decisions bypass debouncing immediately.
        if proposed_decision == "blocked":
            self._clear_vote()
            return self._record_selection(
                decision="blocked",
                instruction="",
                proposed_decision="blocked",
                proposed_instruction=proposed_instruction,
                evidence=evidence,
                reason="planner_cannot_progress",
            )

        if proposed_decision == "request_finish":
            if (
                self.active_instruction is None
                or stall_replan
                or self.finish_confirmations <= 1
            ):
                self._clear_vote()
                return self._record_selection(
                    decision="request_finish",
                    instruction="",
                    proposed_decision="request_finish",
                    proposed_instruction="",
                    evidence=evidence,
                    reason="agent_visual_completion",
                )
            votes = self._bump_vote("__request_finish__")
            if votes >= self.finish_confirmations:
                self._clear_vote()
                return self._record_selection(
                    decision="request_finish",
                    instruction="",
                    proposed_decision="request_finish",
                    proposed_instruction="",
                    evidence=evidence,
                    reason="agent_visual_completion",
                )
            return self._record_selection(
                decision="execute",
                instruction=self.active_instruction,
                proposed_decision="request_finish",
                proposed_instruction="",
                evidence=evidence,
                reason="awaiting_finish_confirmation",
            )

        # proposed_decision == "execute"
        proposed_key = normalize_instruction_key(proposed_instruction)
        if self.active_key is not None and proposed_key == self.active_key:
            self._clear_vote()
            return self._record_selection(
                decision="execute",
                instruction=self.active_instruction or proposed_instruction,
                proposed_decision="execute",
                proposed_instruction=proposed_instruction,
                evidence=evidence,
                reason="continue_subtask",
            )

        if (
            self.active_instruction is None
            or stall_replan
            or self.active_chunks >= self.max_hold_chunks
            or self.switch_confirmations <= 1
        ):
            self._clear_vote()
            return self._record_selection(
                decision="execute",
                instruction=proposed_instruction,
                proposed_decision="execute",
                proposed_instruction=proposed_instruction,
                evidence=evidence,
                reason="accepted_replan",
            )

        votes = self._bump_vote(f"exec:{proposed_key}")
        if votes >= self.switch_confirmations:
            self._clear_vote()
            return self._record_selection(
                decision="execute",
                instruction=proposed_instruction,
                proposed_decision="execute",
                proposed_instruction=proposed_instruction,
                evidence=evidence,
                reason="confirmed_switch",
            )

        return self._record_selection(
            decision="execute",
            instruction=self.active_instruction,
            proposed_decision="execute",
            proposed_instruction=proposed_instruction,
            evidence=evidence,
            reason="awaiting_switch_confirmation",
        )

    def issue(self, instruction: str, version: int, horizon: int, observation_id: int) -> None:
        key = normalize_instruction_key(instruction)
        if self.active_key != key:
            self.active_instruction = instruction
            self.active_key = key
            self.active_chunks = 0
            self.capture()
        self.memory.issue(instruction, version, horizon, observation_id)

    def acknowledge(self, executed_steps: int) -> None:
        self.memory.acknowledge(executed_steps)
        if executed_steps > 0:
            self.active_chunks += 1

    def snapshot(self) -> dict[str, Any]:
        return {
            **self.context(),
            "planner_calls": self.planner_calls,
            "selection": copy.deepcopy(self.last_selection),
            "automatic_stall_stop": self.stop_on_stall,
            "trace_path": str(self.memory.trace_path) if self.memory.trace_path else None,
        }
