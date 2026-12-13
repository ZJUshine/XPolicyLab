"""Stateful open-vocabulary subtask controller for closed-loop hierarchical agents."""

from __future__ import annotations

from collections.abc import Mapping
import copy
from typing import Any

import numpy as np

from .config import COMPLETION_MODES
from .memory import normalize_instruction_key


class HierarchicalController:
    """Manage active subtask lifecycle, chunk budgets, and fail-closed errors."""

    def __init__(
        self,
        planner: Any,
        *,
        completion_mode: str = "agent",
        replan_every_chunks: int = 1,
        max_episode_chunks: int = 250,
        max_rejections: int = 2,
    ) -> None:
        if completion_mode not in COMPLETION_MODES:
            raise ValueError(f"Invalid completion_mode: {completion_mode!r}")
        if type(replan_every_chunks) is not int or replan_every_chunks < 1:
            raise ValueError("replan_every_chunks must be a positive integer")
        if type(max_episode_chunks) is not int or max_episode_chunks < 1:
            raise ValueError("max_episode_chunks must be a positive integer")
        if type(max_rejections) is not int or max_rejections < 1:
            raise ValueError("max_rejections must be a positive integer")
        self.planner = planner
        self.completion_mode = completion_mode
        self.replan_every_chunks = replan_every_chunks
        self.max_episode_chunks = max_episode_chunks
        self.max_rejections = max_rejections
        self.reset("")

    def reset(self, goal: str) -> None:
        self.goal = goal
        self.active_instruction: str | None = None
        self.active_key: str | None = None
        self.version = 0
        self.active_chunks = 0
        self.total_chunks = 0
        self.chunks_since_plan = 0
        self.rejections = 0
        self.last_observation_id = -1
        self.history: list[dict[str, Any]] = []
        self.instruction_sequence: list[str] = []
        self.feedback: dict[str, Any] = {}
        self.terminal: dict[str, Any] | None = None
        self.last_evidence = ""
        self.planner.reset()

    def _event(
        self,
        status: str,
        *,
        decision: str | None = None,
        reason: str | None = None,
        evidence: str = "",
    ) -> dict[str, Any]:
        event = {
            "status": status,
            "observation_id": self.last_observation_id,
            "subtask_version": self.version,
            "decision": decision,
            "instruction": self.active_instruction if status == "ready" else None,
            "reason": reason,
            "evidence": evidence,
            "executed_chunks": self.total_chunks,
        }
        if status in {"blocked", "completed", "failed", "timeout", "cancelled"}:
            self.terminal = copy.deepcopy(event)
        return copy.deepcopy(event)

    def finish(self, status: str, reason: str, *, evidence: str = "") -> dict[str, Any]:
        if status not in {"blocked", "completed", "failed", "timeout", "cancelled"}:
            raise ValueError(f"Invalid terminal status: {status!r}")
        return self._event(status, decision=status, reason=reason, evidence=evidence)

    def _reject(self, error: Exception) -> dict[str, Any]:
        self.rejections += 1
        self.feedback = {
            "result": "planner_error",
            "error": type(error).__name__,
            "detail": str(error),
        }
        status = "failed" if self.rejections >= self.max_rejections else "rejected"
        return self._event(status, reason=f"{type(error).__name__}: {error}")

    def step(self, camera_images: Mapping[str, np.ndarray], observation_id: int) -> dict[str, Any]:
        if self.terminal is not None:
            return copy.deepcopy(self.terminal)
        if type(observation_id) is not int or observation_id <= self.last_observation_id:
            return self._reject(ValueError("observation_id must strictly increase"))
        if not self.goal or not self.goal.strip():
            return self._reject(ValueError("Hierarchical episode requires a nonempty goal"))
        self.last_observation_id = observation_id
        if self.total_chunks >= self.max_episode_chunks:
            return self._event("timeout", reason="episode_chunk_budget_exhausted")

        if self.active_instruction is not None and self.chunks_since_plan < self.replan_every_chunks:
            return self._event(
                "ready",
                decision="continue",
                reason="replan_cadence_hold",
                evidence=self.last_evidence,
            )

        feedback = dict(
            self.feedback,
            active_instruction=self.active_instruction,
            active_executed_chunks=self.active_chunks,
            subtask_completion_verified=False,
        )
        try:
            output = self.planner.choose(
                goal=self.goal,
                images=camera_images,
                history=copy.deepcopy(self.history),
                feedback=copy.deepcopy(feedback),
            )
        except Exception as exc:
            return self._reject(exc)

        self.rejections = 0
        self.feedback = {}
        decision = output["decision"]
        evidence = output.get("evidence", "")
        reason = output.get("selection_reason") or decision
        self.last_evidence = evidence

        if decision == "blocked":
            return self._event("blocked", decision="blocked", reason=reason, evidence=evidence)
        if decision == "request_finish":
            return self._event("completed", decision="request_finish", reason=reason, evidence=evidence)

        instruction = output["instruction"].strip()
        if not instruction:
            return self._reject(ValueError("Planner returned empty instruction for decision='execute'"))
        key = normalize_instruction_key(instruction)
        continuing = self.active_key is not None and key == self.active_key
        if not continuing:
            self.version += 1
            self.active_chunks = 0
            self.active_instruction = instruction
            self.active_key = key
            self.instruction_sequence.append(instruction)
        self.chunks_since_plan = 0
        return self._event(
            "ready",
            decision="continue" if continuing else "execute",
            reason=reason,
            evidence=evidence,
        )

    def record_dispatch(self, version: int) -> None:
        if self.terminal is not None or self.active_instruction is None or version != self.version:
            raise ValueError(
                f"Cannot dispatch stale or inactive subtask (version={version}, active={self.version})"
            )
        self.active_chunks += 1
        self.total_chunks += 1
        self.chunks_since_plan += 1
        entry = {
            "result": "executed_not_completion_verified",
            "subtask_version": self.version,
            "instruction": self.active_instruction,
            "executed_chunks": self.active_chunks,
        }
        if self.history and self.history[-1]["subtask_version"] == self.version:
            self.history[-1] = entry
        else:
            self.history.append(entry)
        self.history = self.history[-64:]
