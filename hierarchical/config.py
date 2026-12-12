"""Configuration dataclasses and loaders for XPolicyLab hierarchical agents."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

import yaml

COMPLETION_MODES = frozenset({"disabled", "guardrail", "agent"})
DEFAULT_IMAGE_KEYS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def _positive_int(name: str, value: Any) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _nonnegative_int(name: str, value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")
    return value


def _parse_bool(raw: str) -> bool:
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {raw!r}")


@dataclass(frozen=True)
class PlannerConfig:
    """Settings for the OpenAI Responses API high-level planner."""

    model: str = "gpt-5.6-sol"
    base_url: str | None = None
    api_key: str | None = field(default=None, repr=False)
    api_key_env: str = "OPENAI_API_KEY,ARK_API_KEY"
    reasoning_effort: str | None = "low"
    max_output_tokens: int = 4096
    request_timeout: float = 120.0
    max_retries: int = 2
    retry_backoff: float = 0.5
    image_keys: tuple[str, ...] = DEFAULT_IMAGE_KEYS
    image_detail: str = "high"
    max_image_size: int = 640
    proxy: str | None = None
    include_initial_images: bool = True
    instruction_style_guidance: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("planner.model must be a nonempty string")
        keys = tuple(self.image_keys)
        if not keys or any(not isinstance(k, str) or not k.strip() for k in keys):
            raise ValueError("planner.image_keys must contain nonempty camera names")
        if len(set(keys)) != len(keys):
            raise ValueError("planner.image_keys must contain unique camera names")
        object.__setattr__(self, "image_keys", keys)
        _positive_int("planner.max_output_tokens", self.max_output_tokens)
        _nonnegative_int("planner.max_retries", self.max_retries)
        _positive_int("planner.max_image_size", self.max_image_size)
        if self.image_detail not in {"low", "high", "auto"}:
            raise ValueError("planner.image_detail must be low, high or auto")
        if self.request_timeout <= 0:
            raise ValueError("planner.request_timeout must be > 0")
        if self.retry_backoff < 0:
            raise ValueError("planner.retry_backoff must be >= 0")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> PlannerConfig:
        raw = dict(data or {})
        if "image_keys" in raw and isinstance(raw["image_keys"], list):
            raw["image_keys"] = tuple(raw["image_keys"])
        return cls(**raw)


@dataclass(frozen=True)
class ObserverConfig:
    """Visual change observer parameters (sensor diagnostic, not a success oracle)."""

    threshold: float = 0.01
    thumbnail_size: int = 32

    def __post_init__(self) -> None:
        if isinstance(self.threshold, bool) or not (0.0 < float(self.threshold) < 1.0):
            raise ValueError("observer.threshold must be strictly between 0 and 1")
        _positive_int("observer.thumbnail_size", self.thumbnail_size)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> ObserverConfig:
        return cls(**dict(data or {}))


@dataclass(frozen=True)
class MemoryConfig:
    """Bounded episode memory and optional disk trace settings."""

    recent_events: int = 16
    summary_subtasks: int = 32
    recent_keyframes: int = 8
    saved_keyframes: int = 64
    trace_dir: str | None = None
    trace_fsync: bool = True

    def __post_init__(self) -> None:
        _positive_int("memory.recent_events", self.recent_events)
        _positive_int("memory.summary_subtasks", self.summary_subtasks)
        _positive_int("memory.recent_keyframes", self.recent_keyframes)
        _positive_int("memory.saved_keyframes", self.saved_keyframes)
        if type(self.trace_fsync) is not bool:
            raise ValueError("memory.trace_fsync must be a bool")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> MemoryConfig:
        raw = dict(data or {})
        if raw.get("trace_dir") == "":
            raw["trace_dir"] = None
        return cls(**raw)


@dataclass(frozen=True)
class HarnessConfig:
    """Scheduling, hysteresis/debouncing, and stall-handling parameters."""

    min_subtask_chunks: int = 2
    switch_confirmations: int = 2
    finish_confirmations: int = 1
    max_hold_chunks: int = 8
    no_change_patience: int = 4
    max_stall_replans: int = 2
    stop_on_stall: bool = False
    keyframe_interval_chunks: int = 8
    observer: ObserverConfig = field(default_factory=ObserverConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)

    def __post_init__(self) -> None:
        for name in (
            "min_subtask_chunks",
            "switch_confirmations",
            "finish_confirmations",
            "max_hold_chunks",
            "no_change_patience",
            "max_stall_replans",
            "keyframe_interval_chunks",
        ):
            _positive_int(f"harness.{name}", getattr(self, name))
        if self.min_subtask_chunks > self.max_hold_chunks:
            raise ValueError("harness.max_hold_chunks must be >= harness.min_subtask_chunks")
        if type(self.stop_on_stall) is not bool:
            raise ValueError("harness.stop_on_stall must be a bool")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> HarnessConfig:
        raw = dict(data or {})
        observer = raw.pop("observer", None)
        memory = raw.pop("memory", None)
        if isinstance(observer, Mapping):
            raw["observer"] = ObserverConfig.from_dict(observer)
        elif observer is not None:
            raw["observer"] = observer
        if isinstance(memory, Mapping):
            raw["memory"] = MemoryConfig.from_dict(memory)
        elif memory is not None:
            raw["memory"] = memory
        return cls(**raw)


@dataclass(frozen=True)
class HierarchicalConfig:
    """Top-level configuration for the XPolicyLab open-vocab Hierarchical Agent."""

    completion_mode: str = "guardrail"
    replan_every_chunks: int = 1
    max_episode_chunks: int = 250
    max_rejections: int = 2
    instruction_prefix: str = ""
    reset_low_level_on_switch: bool = True
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    harness: HarnessConfig = field(default_factory=HarnessConfig)

    def __post_init__(self) -> None:
        if self.completion_mode not in COMPLETION_MODES:
            raise ValueError(
                f"completion_mode must be one of {sorted(COMPLETION_MODES)}, got {self.completion_mode!r}"
            )
        _positive_int("replan_every_chunks", self.replan_every_chunks)
        _positive_int("max_episode_chunks", self.max_episode_chunks)
        _positive_int("max_rejections", self.max_rejections)
        if not isinstance(self.instruction_prefix, str):
            raise ValueError("instruction_prefix must be a string")
        if type(self.reset_low_level_on_switch) is not bool:
            raise ValueError("reset_low_level_on_switch must be a bool")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> HierarchicalConfig:
        raw = dict(data or {})
        planner = raw.pop("planner", None)
        harness = raw.pop("harness", None)
        if isinstance(planner, Mapping):
            raw["planner"] = PlannerConfig.from_dict(planner)
        elif planner is not None:
            raw["planner"] = planner
        if isinstance(harness, Mapping):
            raw["harness"] = HarnessConfig.from_dict(harness)
        elif harness is not None:
            raw["harness"] = harness
        return cls(**raw)

    @classmethod
    def from_yaml(cls, path: str | Path) -> HierarchicalConfig:
        with open(path, encoding="utf-8") as fp:
            loaded = yaml.safe_load(fp) or {}
        section = loaded.get("hierarchical", loaded)
        return cls.from_dict(section)

    def with_env_overrides(self, env: Mapping[str, str] | None = None) -> HierarchicalConfig:
        """Apply optional ``XPL_HIERARCHICAL_*`` / ``OPENAI_*`` environment overrides."""
        environ = os.environ if env is None else env
        planner_kwargs = dict(self.planner.__dict__)
        harness_kwargs = dict(self.harness.__dict__)
        memory_kwargs = dict(self.harness.memory.__dict__)
        top_kwargs = dict(self.__dict__)

        if environ.get("XPL_HIERARCHICAL_MODEL"):
            planner_kwargs["model"] = environ["XPL_HIERARCHICAL_MODEL"].strip()
        elif environ.get("OPENAI_PLANNER_MODEL"):
            planner_kwargs["model"] = environ["OPENAI_PLANNER_MODEL"].strip()

        if environ.get("XPL_HIERARCHICAL_BASE_URL"):
            planner_kwargs["base_url"] = environ["XPL_HIERARCHICAL_BASE_URL"].strip()
        elif environ.get("OPENAI_BASE_URL") and not planner_kwargs.get("base_url"):
            planner_kwargs["base_url"] = environ["OPENAI_BASE_URL"].strip()

        if environ.get("XPL_HIERARCHICAL_API_KEY_ENV"):
            planner_kwargs["api_key_env"] = environ["XPL_HIERARCHICAL_API_KEY_ENV"].strip()
        elif environ.get("OPENAI_API_KEY_ENV"):
            planner_kwargs["api_key_env"] = environ["OPENAI_API_KEY_ENV"].strip()

        if environ.get("XPL_HIERARCHICAL_REASONING_EFFORT"):
            effort = environ["XPL_HIERARCHICAL_REASONING_EFFORT"].strip()
            planner_kwargs["reasoning_effort"] = None if effort.lower() == "none" else effort

        if environ.get("XPL_HIERARCHICAL_COMPLETION_MODE"):
            top_kwargs["completion_mode"] = environ["XPL_HIERARCHICAL_COMPLETION_MODE"].strip()

        if environ.get("XPL_HIERARCHICAL_TRACE_DIR"):
            memory_kwargs["trace_dir"] = environ["XPL_HIERARCHICAL_TRACE_DIR"].strip()

        for env_key, attr in (
            ("XPL_HIERARCHICAL_MIN_SUBTASK_CHUNKS", "min_subtask_chunks"),
            ("XPL_HIERARCHICAL_SWITCH_CONFIRMATIONS", "switch_confirmations"),
            ("XPL_HIERARCHICAL_FINISH_CONFIRMATIONS", "finish_confirmations"),
            ("XPL_HIERARCHICAL_MAX_HOLD_CHUNKS", "max_hold_chunks"),
            ("XPL_HIERARCHICAL_NO_CHANGE_PATIENCE", "no_change_patience"),
            ("XPL_HIERARCHICAL_MAX_STALL_REPLANS", "max_stall_replans"),
        ):
            if environ.get(env_key):
                harness_kwargs[attr] = int(environ[env_key])

        if environ.get("XPL_HIERARCHICAL_STOP_ON_STALL"):
            harness_kwargs["stop_on_stall"] = _parse_bool(environ["XPL_HIERARCHICAL_STOP_ON_STALL"])

        if environ.get("XPL_HIERARCHICAL_REPLAN_EVERY_CHUNKS"):
            top_kwargs["replan_every_chunks"] = int(environ["XPL_HIERARCHICAL_REPLAN_EVERY_CHUNKS"])

        if environ.get("XPL_HIERARCHICAL_MAX_EPISODE_CHUNKS"):
            top_kwargs["max_episode_chunks"] = int(environ["XPL_HIERARCHICAL_MAX_EPISODE_CHUNKS"])

        harness_kwargs["memory"] = MemoryConfig(**memory_kwargs)
        top_kwargs["planner"] = PlannerConfig(**planner_kwargs)
        top_kwargs["harness"] = HarnessConfig(**harness_kwargs)
        return HierarchicalConfig(**top_kwargs)
