"""Delegate server-side low-level model loading to the configured base VLA policy."""

from __future__ import annotations

import importlib
import os
from typing import Any


def Model(deploy_cfg: dict[str, Any]):
    base_policy = (
        os.environ.get("XPL_HIERARCHICAL_BASE_POLICY")
        or deploy_cfg.get("base_policy_name")
        or "Pi_05"
    )
    if base_policy == "Hierarchical_Agent":
        raise ValueError("base_policy_name must point to a concrete low-level VLA policy, not Hierarchical_Agent")
    module = importlib.import_module(f"XPolicyLab.policy.{base_policy}.model")
    base_cfg = dict(deploy_cfg, policy_name=base_policy)
    return module.Model(base_cfg)
