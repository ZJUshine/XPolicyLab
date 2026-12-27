"""Load upstream FluxVLA planning & AgentHarness modules as an independent dependency.

Supports two setups seamlessly:
1. Full upstream ``fluxvla`` environment (``import fluxvla.planning.openai`` succeeds directly).
2. Lightweight source checkout (``FLUXVLA_SRC_DIR`` or ``<policy_dir>/fluxvla_src``) where
   only API-VLM planning + AgentHarness + XPolicyLab WS dependencies are installed, without
   requiring FluxVLA's training-only ``transformers==5.3.0`` / ``mmengine`` / CUDA extensions.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import os
from pathlib import Path
import sys
import types
from typing import Any

_POLICY_DIR = Path(__file__).resolve().parent
_DEFAULT_SRC_DIR = _POLICY_DIR / "fluxvla_src"


class _MinimalRegistry:
    """Minimal drop-in for ``fluxvla.engines.utils.registry.Registry``."""

    def __init__(self, name: str):
        self.name = name
        self._modules: dict[str, Any] = {}

    def register_module(self, name: str | None = None, force: bool = False, module: Any = None):
        def _register(cls: Any) -> Any:
            key = name or cls.__name__
            self._modules[key] = cls
            return cls

        if module is not None:
            return _register(module)
        return _register

    def get(self, name: str) -> Any:
        return self._modules.get(name)


@dataclass(frozen=True)
class FluxVlaModules:
    """Resolved upstream FluxVLA classes used by the hierarchical adapter."""

    OpenAISubtaskPlanner: Any
    TrainingSubtaskCandidate: Any
    TrainingSubtaskController: Any
    validate_choice: Any
    AgentHarness: Any
    src_root: Path | None
    OpenAIResponsesClient: Any = None
    planner_camera_observation: Any = None


def resolve_fluxvla_src_dir(explicit: str | Path | None = None) -> Path | None:
    """Locate the FluxVLA repository root containing ``fluxvla/planning/openai.py``."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env_dir = os.environ.get("FLUXVLA_SRC_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.append(_DEFAULT_SRC_DIR)

    for cand in candidates:
        resolved = cand.resolve()
        if (resolved / "fluxvla" / "planning" / "openai.py").is_file():
            return resolved
    return None


def _ensure_namespace_pkg(name: str, pkg_dir: Path) -> types.ModuleType:
    mod = sys.modules.get(name)
    if mod is not None:
        return mod
    mod = types.ModuleType(name)
    mod.__path__ = [str(pkg_dir)]
    mod.__package__ = name
    mod.__file__ = str(pkg_dir / "__init__.py")
    sys.modules[name] = mod
    return mod


def _install_lightweight_stubs(src_root: Path) -> None:
    pkg_root = src_root / "fluxvla"
    _ensure_namespace_pkg("fluxvla", pkg_root)
    _ensure_namespace_pkg("fluxvla.engines", pkg_root / "engines")
    _ensure_namespace_pkg("fluxvla.engines.utils", pkg_root / "engines" / "utils")
    # Avoid executing fluxvla/planning/__init__.py which eagerly imports local_vlm (torch/safetensors).
    _ensure_namespace_pkg("fluxvla.planning", pkg_root / "planning")
    _ensure_namespace_pkg("fluxvla.harness", pkg_root / "harness")

    if "fluxvla.engines.utils.root" not in sys.modules:
        root_mod = types.ModuleType("fluxvla.engines.utils.root")
        root_mod.PLANNERS = _MinimalRegistry("planners")
        root_mod.TASK_MONITORS = _MinimalRegistry("task_monitors")
        root_mod.POLICIES = _MinimalRegistry("policies")
        sys.modules["fluxvla.engines.utils.root"] = root_mod


def load_fluxvla_modules(src_dir: str | Path | None = None) -> FluxVlaModules:
    """Import upstream FluxVLA planning and harness classes."""
    src_root = resolve_fluxvla_src_dir(src_dir)

    # Path 1: if already imported cleanly in full FluxVLA env, reuse directly.
    if "fluxvla.planning.openai" in sys.modules and "fluxvla.harness.runtime" in sys.modules:
        openai_mod = sys.modules["fluxvla.planning.openai"]
        backends_mod = importlib.import_module("fluxvla.planning.backends")
        ts_mod = importlib.import_module("fluxvla.planning.training_subtasks")
        cat_mod = importlib.import_module("fluxvla.planning.catalog")
        harness_mod = sys.modules["fluxvla.harness.runtime"]
        return FluxVlaModules(
            OpenAISubtaskPlanner=openai_mod.OpenAISubtaskPlanner,
            OpenAIResponsesClient=openai_mod.OpenAIResponsesClient,
            planner_camera_observation=backends_mod._planner_camera_observation,
            TrainingSubtaskCandidate=ts_mod.TrainingSubtaskCandidate,
            TrainingSubtaskController=ts_mod.TrainingSubtaskController,
            validate_choice=cat_mod.validate_choice,
            AgentHarness=harness_mod.AgentHarness,
            src_root=src_root,
        )

    # Path 2: try lightweight direct source loading first when a source checkout is present,
    # avoiding fluxvla/__init__.py's strict training-only dependency checks.
    if src_root is not None:
        if str(src_root) not in sys.path:
            sys.path.insert(0, str(src_root))
        _install_lightweight_stubs(src_root)
        cat_mod = importlib.import_module("fluxvla.planning.catalog")
        backends_mod = importlib.import_module("fluxvla.planning.backends")
        ts_mod = importlib.import_module("fluxvla.planning.training_subtasks")
        openai_mod = importlib.import_module("fluxvla.planning.openai")
        harness_mod = importlib.import_module("fluxvla.harness.runtime")
        return FluxVlaModules(
            OpenAISubtaskPlanner=openai_mod.OpenAISubtaskPlanner,
            OpenAIResponsesClient=openai_mod.OpenAIResponsesClient,
            planner_camera_observation=backends_mod._planner_camera_observation,
            TrainingSubtaskCandidate=ts_mod.TrainingSubtaskCandidate,
            TrainingSubtaskController=ts_mod.TrainingSubtaskController,
            validate_choice=cat_mod.validate_choice,
            AgentHarness=harness_mod.AgentHarness,
            src_root=src_root,
        )

    # Path 3: fallback to a pip-installed full FluxVLA package in the active Python environment.
    try:
        cat_mod = importlib.import_module("fluxvla.planning.catalog")
        backends_mod = importlib.import_module("fluxvla.planning.backends")
        ts_mod = importlib.import_module("fluxvla.planning.training_subtasks")
        openai_mod = importlib.import_module("fluxvla.planning.openai")
        harness_mod = importlib.import_module("fluxvla.harness.runtime")
    except Exception as exc:
        raise ImportError(
            "FluxVLA source package not found. Install it as an independent dependency via "
            "`bash XPolicyLab/policy/FluxVLA/install.sh` or set `FLUXVLA_SRC_DIR` to a local "
            "checkout of https://github.com/FluxVLA/FluxVLA."
        ) from exc

    return FluxVlaModules(
        OpenAISubtaskPlanner=openai_mod.OpenAISubtaskPlanner,
        OpenAIResponsesClient=openai_mod.OpenAIResponsesClient,
        planner_camera_observation=backends_mod._planner_camera_observation,
        TrainingSubtaskCandidate=ts_mod.TrainingSubtaskCandidate,
        TrainingSubtaskController=ts_mod.TrainingSubtaskController,
        validate_choice=cat_mod.validate_choice,
        AgentHarness=harness_mod.AgentHarness,
        src_root=None,
    )
