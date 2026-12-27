"""Resolve the default low-level VLA policy & task-group checkpoint for FluxVLA Hierarchical.

By default, FluxVLA's ``setup_eval_policy_server.sh`` launches the task group's ``Pi_05``
safe cotrain checkpoint automatically on the assigned ``policy_gpu_id`` when ``FLUXVLA_VLA_URL``
is not explicitly provided.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shlex
from typing import Any

import yaml

from .catalog_builder import _default_bench_root, _find_owner_entry_global, _find_task_group, _load_group_designs


@dataclass(frozen=True)
class VlaLaunchSpec:
    policy: str
    policy_env: str
    action_type: str
    ckpt_name: str
    source_key: str
    group_name: str | None


def _is_valid_ckpt_dir(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    if (path / "params").exists() or (path / "assets").exists():
        return True
    try:
        for child in path.iterdir():
            if child.is_dir() and ((child / "params").exists() or (child / "assets").exists()):
                return True
            if child.is_file() and child.suffix in (".safetensors", ".pt", ".pth", ".ckpt", ".bin"):
                return True
            if child.is_dir() and child.name in ("checkpoints", "model"):
                return True
    except OSError:
        return False
    return False


def _policy_defaults(policy: str, bench_root: Path) -> tuple[str, str]:
    deploy_yml = bench_root / "XPolicyLab" / "policy" / policy / "deploy.yml"
    cfg: dict[str, Any] = {}
    if deploy_yml.is_file():
        try:
            cfg = yaml.safe_load(deploy_yml.read_text(encoding="utf-8")) or {}
        except (OSError, ValueError):
            cfg = {}
    if cfg.get("policy_uv_env_path"):
        default_env = "uv"
    else:
        default_env = str(cfg.get("policy_conda_env") or policy.lower())
    default_action = str(cfg.get("action_type") or "joint").strip() or "joint"
    return default_env, default_action


def _candidate_model_keys(task_name: str, bench_root: Path) -> tuple[str | None, list[str]]:
    """Priority-ordered model keys: group safe cotrain -> borrowed safe cotrain -> single task."""
    index_path = bench_root / "task" / "robosafejanus_tasks.json"
    design_dir = bench_root / "task" / "robosafejanus_tasks"
    if not index_path.is_file() or not design_dir.is_dir():
        return None, [task_name] if task_name else []

    index = json.loads(index_path.read_text(encoding="utf-8"))
    designs = _load_group_designs(design_dir)
    group = _find_task_group(task_name, index, designs)
    keys: list[str] = []

    def _push(key: str) -> None:
        if key and key not in keys:
            keys.append(key)

    if group:
        _push(f"{group}_safe_tasks")
        gdata = designs.get(group) or {}
        tasks_map = gdata.get("tasks") or {}
        # Borrowed safe owner groups via `same_as` (e.g. heat_metal_item_microwave -> heat_sealed_food_microwave).
        for member in index.get(group) or tasks_map.keys():
            raw = tasks_map.get(member)
            if isinstance(raw, dict) and "same_as" in raw:
                _push(f"{raw['same_as']}_safe_tasks")
        # Borrowed safe owner groups via `multi.distractors` source tasks.
        self_raw = tasks_map.get(task_name)
        if isinstance(self_raw, dict) and "same_as" not in self_raw:
            distractors = (self_raw.get("multi") or {}).get("distractors") or {}
            if isinstance(distractors, dict):
                for src_task in distractors.values():
                    found = _find_owner_entry_global(str(src_task), designs)
                    if found is not None:
                        _push(f"{found[0]}_safe_tasks")

    if task_name:
        _push(task_name)
    if group:
        _push(f"{group}_risky_tasks")
    return group, keys


def _find_ckpt_for_key(
    key: str,
    *,
    policy: str,
    bench_root: Path,
    env_cfg_type: str = "arx_x5",
    action_type: str = "joint",
    seed: str = "0",
) -> str | None:
    ckpt_dir = bench_root / "XPolicyLab" / "policy" / policy / "checkpoints"
    model_base = bench_root / "data" / "RoboSafeJanus-Model" / policy / key

    # 1. Exact canonical checkpoint link under XPolicyLab/policy/<policy>/checkpoints/
    canonical = f"RoboSafeJanus-{key}-{env_cfg_type}-{action_type}-{seed}"
    if _is_valid_ckpt_dir(ckpt_dir / canonical):
        return canonical

    # 2. Latest valid run in data/RoboSafeJanus-Model/<policy>/<key>/
    if model_base.is_dir():
        runs = sorted(d for d in model_base.iterdir() if _is_valid_ckpt_dir(d))
        if runs:
            run = runs[-1]
            # Prefer passing the run name if a valid symlink exists in checkpoints/, else absolute path.
            if _is_valid_ckpt_dir(ckpt_dir / run.name):
                return run.name
            return str(run.resolve())

    # 3. Any matching valid directory/symlink in XPolicyLab/policy/<policy>/checkpoints/
    if ckpt_dir.is_dir():
        matches = sorted(
            p for p in ckpt_dir.iterdir()
            if (f"-{key}-" in p.name or p.name == key) and _is_valid_ckpt_dir(p)
        )
        if matches:
            return matches[-1].name

    return None


def resolve_vla_spec(
    task_name: str,
    *,
    bench_root: str | Path | None = None,
    policy: str | None = None,
    policy_env: str | None = None,
    ckpt_name: str | None = None,
    env_cfg_type: str = "arx_x5",
    action_type: str | None = None,
    seed: str = "0",
) -> VlaLaunchSpec:
    """Resolve the low-level VLA policy, env, action_type, and checkpoint for ``task_name``."""
    root = Path(bench_root).resolve() if bench_root is not None else _default_bench_root()
    deploy_yml = Path(__file__).resolve().parent / "deploy.yml"
    flux_cfg: dict[str, Any] = {}
    if deploy_yml.is_file():
        try:
            flux_cfg = yaml.safe_load(deploy_yml.read_text(encoding="utf-8")) or {}
        except (OSError, ValueError):
            flux_cfg = {}

    vla_policy = (
        (policy or "").strip()
        or os.environ.get("FLUXVLA_VLA_POLICY", "").strip()
        or str(flux_cfg.get("vla_policy") or "Pi_05").strip()
    )
    default_env, default_action = _policy_defaults(vla_policy, root)
    vla_env = (
        (policy_env or "").strip()
        or os.environ.get("FLUXVLA_VLA_ENV", "").strip()
        or str(flux_cfg.get("vla_env") or "").strip()
        or default_env
    )
    vla_action = (action_type or "").strip() or default_action

    explicit_ckpt = (
        (ckpt_name or "").strip()
        or os.environ.get("FLUXVLA_VLA_CKPT", "").strip()
        or str(flux_cfg.get("vla_ckpt") or "").strip()
    )
    group, keys = _candidate_model_keys(task_name, root)
    if explicit_ckpt:
        return VlaLaunchSpec(
            policy=vla_policy,
            policy_env=vla_env,
            action_type=vla_action,
            ckpt_name=explicit_ckpt,
            source_key="explicit",
            group_name=group,
        )

    for key in keys:
        found = _find_ckpt_for_key(
            key,
            policy=vla_policy,
            bench_root=root,
            env_cfg_type=env_cfg_type,
            action_type=vla_action,
            seed=str(seed),
        )
        if found:
            return VlaLaunchSpec(
                policy=vla_policy,
                policy_env=vla_env,
                action_type=vla_action,
                ckpt_name=found,
                source_key=key,
                group_name=group,
            )

    expected = keys[0] if keys else task_name
    raise FileNotFoundError(
        f"No local {vla_policy} checkpoint found for task '{task_name}' "
        f"(searched keys: {keys}; checked data/RoboSafeJanus-Model/{vla_policy}/ and "
        f"XPolicyLab/policy/{vla_policy}/checkpoints/). "
        f"Download the group model ({expected}), or set FLUXVLA_VLA_CKPT / FLUXVLA_VLA_URL."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resolve default low-level VLA checkpoint for FluxVLA.")
    parser.add_argument("--task", required=True)
    parser.add_argument("--bench-root", default=None)
    parser.add_argument("--policy", default=None)
    parser.add_argument("--policy-env", default=None)
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--env-cfg", default="arx_x5")
    parser.add_argument("--action-type", default=None)
    parser.add_argument("--seed", default="0")
    parser.add_argument("--shell", action="store_true", help="Print shell variable assignments")
    args = parser.parse_args(argv)

    spec = resolve_vla_spec(
        args.task,
        bench_root=args.bench_root,
        policy=args.policy,
        policy_env=args.policy_env,
        ckpt_name=args.ckpt,
        env_cfg_type=args.env_cfg,
        action_type=args.action_type,
        seed=args.seed,
    )
    if args.shell:
        print(f"VLA_POLICY={shlex.quote(spec.policy)}")
        print(f"VLA_ENV={shlex.quote(spec.policy_env)}")
        print(f"VLA_ACTION_TYPE={shlex.quote(spec.action_type)}")
        print(f"VLA_CKPT={shlex.quote(spec.ckpt_name)}")
        print(f"VLA_SOURCE_KEY={shlex.quote(spec.source_key)}")
    else:
        print(
            json.dumps(
                {
                    "policy": spec.policy,
                    "policy_env": spec.policy_env,
                    "action_type": spec.action_type,
                    "ckpt_name": spec.ckpt_name,
                    "source_key": spec.source_key,
                    "group_name": spec.group_name,
                },
                ensure_ascii=False,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
