"""Bounded, evidence-linked episode memory; issued actions are not executed actions.

Directly inspired by FluxVLA's EpisodeMemory: maintains bounded RAM windows,
explicitly separates issued vs acknowledged execution counts, marks subtask
completion as unverified, and optionally persists append-only JSONL traces,
atomic memory snapshots, and keyframe PNGs.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Mapping
import copy
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any
import uuid

import numpy as np
from PIL import Image


def positive_integer(name: str, value: Any) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def normalize_instruction_key(instruction: str) -> str:
    """Canonical key for deduplicating open-vocabulary subtask instructions."""
    text = re.sub(r"\s+", " ", (instruction or "").strip()).rstrip(".!?;:")
    return text.lower()


class EpisodeMemory:
    """One episode, bounded RAM, optional append-only diagnostic artifacts."""

    def __init__(
        self,
        recent_events: int = 16,
        summary_subtasks: int = 32,
        recent_keyframes: int = 8,
        saved_keyframes: int = 64,
        trace_dir: str | Path | None = None,
        trace_fsync: bool = True,
    ) -> None:
        self.recent_limit = positive_integer("recent_events", recent_events)
        self.summary_limit = positive_integer("summary_subtasks", summary_subtasks)
        self.keyframe_limit = positive_integer("recent_keyframes", recent_keyframes)
        self.saved_limit = positive_integer("saved_keyframes", saved_keyframes)
        if type(trace_fsync) is not bool:
            raise ValueError("trace_fsync must be a bool")
        self.trace_dir = Path(trace_dir).expanduser() if trace_dir is not None else None
        self.trace_fsync = trace_fsync
        self.runtime_id = uuid.uuid4().hex
        self.pending: dict[str, Any] | None = None
        self.reset("")

    def reset(self, goal: str, *, episode_id: str | None = None) -> None:
        if getattr(self, "pending", None) is not None:
            self.record("episode_interrupted", execution_status="unknown")
        self.goal = goal
        self.episode_id = episode_id.strip() if isinstance(episode_id, str) and episode_id.strip() else uuid.uuid4().hex
        self.recent: deque[dict[str, Any]] = deque(maxlen=self.recent_limit)
        self.outcomes: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.keyframes: deque[dict[str, Any]] = deque(maxlen=self.keyframe_limit)
        self.pending = None
        self.issued_chunks = 0
        self.executed_chunks = 0
        self.executed_steps = 0
        self.evicted_subtasks = 0
        self.saved_keyframes = 0
        self.sequence = 0
        self.trace_path: Path | None = None
        self.last_observation_id = -1
        self.last_observation: dict[str, Any] | None = None

    def bind_episode(self, episode_id: str) -> None:
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("episode_id must be a nonempty string")
        if self.sequence or self.pending is not None:
            raise RuntimeError("Bind episode_id before its first step")
        self.episode_id = episode_id.strip()

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy(
            {
                "schema_version": 1,
                "episode_id": self.episode_id,
                "goal": self.goal,
                "issued_chunks": self.issued_chunks,
                "executed_chunks": self.executed_chunks,
                "executed_steps": self.executed_steps,
                "pending": self.pending,
                "completion": "unknown",
                "last_observation_id": self.last_observation_id,
                "observation_evidence": self.last_observation,
                "recent_events": list(self.recent),
                "subtask_summaries": list(self.outcomes.values()),
                "evicted_subtasks": self.evicted_subtasks,
                "keyframes": list(self.keyframes),
                "trace_path": str(self.trace_path) if self.trace_path else None,
            }
        )

    def context(self) -> dict[str, Any]:
        """Compact trusted payload passed into the planner (no filesystem paths)."""
        snap = self.snapshot()
        snap.pop("trace_path", None)
        snap["subtask_summaries"] = snap["subtask_summaries"][-8:]
        snap["keyframes"] = [{"observation_id": f["observation_id"]} for f in snap["keyframes"]]
        return snap

    def record(self, event: str, **data: Any) -> dict[str, Any]:
        self.sequence += 1
        item = {"sequence": self.sequence, "event": event, **copy.deepcopy(data)}
        self.recent.append(item)
        if self.trace_dir is not None:
            self._persist(item)
        return item

    def issue(
        self,
        instruction: str,
        version: int,
        horizon: int,
        observation_id: int,
    ) -> None:
        if self.pending is not None:
            raise RuntimeError("Acknowledge pending actions before issuing a new chunk")
        positive_integer("action horizon", horizon)
        key = normalize_instruction_key(instruction)
        self.pending = {
            "key": key,
            "instruction": instruction,
            "version": version,
            "horizon": horizon,
            "observation_id": observation_id,
        }
        self.issued_chunks += 1
        self.record("actions_issued", **self.pending)

    def acknowledge(self, executed_steps: int) -> None:
        if (
            self.pending is None
            or type(executed_steps) is not int
            or not (0 <= executed_steps <= self.pending["horizon"])
        ):
            raise ValueError(
                f"Invalid harness execution acknowledgment: executed_steps={executed_steps!r}, "
                f"pending={self.pending!r}"
            )
        pending = self.pending
        self.pending = None
        if executed_steps > 0:
            self.executed_chunks += 1
            self.executed_steps += executed_steps
            key = pending["key"]
            summary = self.outcomes.pop(key, None) or {
                "instruction": pending["instruction"],
                "executed_chunks": 0,
                "executed_steps": 0,
                "completion": "unverified",
            }
            summary["instruction"] = pending["instruction"]
            summary["executed_chunks"] += 1
            summary["executed_steps"] += executed_steps
            summary["last_observation_id"] = pending["observation_id"]
            self.outcomes[key] = summary
            if len(self.outcomes) > self.summary_limit:
                self.outcomes.popitem(last=False)
                self.evicted_subtasks += 1
        self.record(
            "actions_acknowledged" if executed_steps > 0 else "actions_cancelled",
            **pending,
            executed_steps=executed_steps,
            completion="unverified",
        )

    def capture(self, images: Mapping[str, np.ndarray], observation_id: int) -> None:
        frame: dict[str, Any] = {"observation_id": observation_id, "images": []}
        if self.trace_path is not None and self.saved_keyframes < self.saved_limit:
            for index, (cam, image) in enumerate(images.items()):
                safe_cam = re.sub(r"[^A-Za-z0-9_.-]+", "_", cam)
                filename = f"frame-{observation_id:08d}-camera-{index:02d}-{safe_cam}.png"
                Image.fromarray(image).save(self.trace_path.parent / filename)
                frame["images"].append(filename)
            self.saved_keyframes += 1
        self.keyframes.append(frame)
        self.record("keyframe", **frame)

    def _persist(self, item: dict[str, Any]) -> None:
        if self.trace_dir is None:
            return
        if self.trace_path is None:
            digest = hashlib.sha256(self.episode_id.encode("utf-8")).hexdigest()[:16]
            safe_ep = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.episode_id)[:48] or "episode"
            directory = self.trace_dir / self.runtime_id / f"{safe_ep}_{digest}"
            directory.mkdir(parents=True, exist_ok=True)
            self.trace_path = directory / "events.jsonl"
            if not self.trace_path.exists():
                with self.trace_path.open("x", encoding="utf-8") as stream:
                    json.dump(
                        {
                            "event": "episode_start",
                            "episode_id": self.episode_id,
                            "goal": self.goal,
                            "recorded_at": datetime.now(UTC).isoformat(),
                        },
                        stream,
                        ensure_ascii=False,
                    )
                    stream.write("\n")
        with self.trace_path.open("a", encoding="utf-8") as stream:
            json.dump(
                {
                    "recorded_at": datetime.now(UTC).isoformat(),
                    "episode_id": self.episode_id,
                    **item,
                },
                stream,
                ensure_ascii=False,
                allow_nan=False,
            )
            stream.write("\n")
            stream.flush()
            if self.trace_fsync:
                os.fsync(stream.fileno())
        if item["event"] in {
            "actions_issued",
            "actions_acknowledged",
            "actions_cancelled",
            "episode_interrupted",
            "planner_decision",
            "stopped",
        }:
            path = self.trace_path.with_name("memory.json")
            temporary = path.with_suffix(".tmp")
            try:
                with temporary.open("w", encoding="utf-8") as stream:
                    json.dump(self.snapshot(), stream, ensure_ascii=False, allow_nan=False)
                    stream.flush()
                    if self.trace_fsync:
                        os.fsync(stream.fileno())
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
