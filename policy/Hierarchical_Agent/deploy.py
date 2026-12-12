"""Client-side closed-loop Hierarchical Agent deployment entry for XPolicyLab."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from XPolicyLab.hierarchical import (
    HierarchicalAgentRuntime,
    HierarchicalConfig,
    run_hierarchical_episode,
    run_hierarchical_episode_batch,
)

_DEPLOY_YML = Path(__file__).resolve().parent / "deploy.yml"


def load_hierarchical_config(task_env: Any | None = None) -> HierarchicalConfig:
    """Resolve hierarchical config from deploy.yml + env overrides (or task_env override)."""
    if task_env is not None:
        attached = getattr(task_env, "hierarchical_config", None)
        if isinstance(attached, HierarchicalConfig):
            return attached
    base = HierarchicalConfig.from_yaml(_DEPLOY_YML)
    return base.with_env_overrides()


def eval_one_episode(
    TASK_ENV: Any,
    model_client: Any,
    *,
    config: HierarchicalConfig | None = None,
    goal_resolver: Callable[[Any, int, Mapping[str, Any]], str] | None = None,
    on_episode_end: Callable[[int, dict[str, Any]], None] | None = None,
    runtime: HierarchicalAgentRuntime | None = None,
) -> dict[str, Any]:
    cfg = config or load_hierarchical_config(TASK_ENV)
    rt = runtime if runtime is not None else HierarchicalAgentRuntime(cfg)
    rt.validate_ready()
    return run_hierarchical_episode(
        TASK_ENV,
        model_client,
        rt,
        goal_resolver=goal_resolver,
        on_episode_end=on_episode_end,
    )


def eval_one_episode_batch(
    TASK_ENV: Any,
    model_client: Any,
    *,
    config: HierarchicalConfig | None = None,
    goal_resolver: Callable[[Any, int, Mapping[str, Any]], str] | None = None,
    on_episode_end: Callable[[int, dict[str, Any]], None] | None = None,
    runtime_factory: Callable[[int], HierarchicalAgentRuntime] | None = None,
) -> dict[int, dict[str, Any]]:
    cfg = config or load_hierarchical_config(TASK_ENV)

    def _default_factory(_env_idx: int) -> HierarchicalAgentRuntime:
        rt = HierarchicalAgentRuntime(cfg)
        rt.validate_ready()
        return rt

    factory = runtime_factory or _default_factory
    return run_hierarchical_episode_batch(
        TASK_ENV,
        model_client,
        factory,
        goal_resolver=goal_resolver,
        on_episode_end=on_episode_end,
    )
