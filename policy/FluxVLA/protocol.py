"""Shared constants and observation helpers for the FluxVLA XPolicyLab adapter."""

from __future__ import annotations

from typing import Any

import numpy as np

STATUS_KEY = "_fluxvla_status"

# Map FluxVLA planner camera keys -> RoboDojo observation vision candidate keys.
CAMERA_CANDIDATES: dict[str, tuple[str, ...]] = {
    "cam_high": ("cam_high", "cam_head", "head_camera", "top_camera"),
    "cam_left_wrist": ("cam_left_wrist", "left_camera", "left_wrist", "wrist_left"),
    "cam_right_wrist": ("cam_right_wrist", "right_camera", "right_wrist", "wrist_right"),
}


def ensure_hwc_uint8(image: Any) -> np.ndarray:
    """Normalize an RGB array (HWC or CHW, float [0, 1] or uint8) into HWC uint8."""
    arr = np.asarray(image)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D image array, got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.clip(arr, 0.0, 1.0)
        arr = (arr * 255.0).round().astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.shape[-1] == 3:
        return np.ascontiguousarray(arr)
    if arr.shape[0] == 3:
        return np.ascontiguousarray(np.transpose(arr, (1, 2, 0)))
    if arr.shape[-1] == 4:
        return np.ascontiguousarray(arr[..., :3])
    raise ValueError(f"Unsupported RGB image shape: {arr.shape}")


def extract_planner_images(
    raw_obs: dict[str, Any], image_keys: tuple[str, ...] = ("cam_high", "cam_left_wrist", "cam_right_wrist")
) -> dict[str, np.ndarray]:
    """Extract HWC uint8 RGB images keyed by FluxVLA camera names from a RoboDojo obs dict."""
    vision = raw_obs.get("vision")
    images_flat = raw_obs.get("images")
    out: dict[str, np.ndarray] = {}
    for key in image_keys:
        candidates = CAMERA_CANDIDATES.get(key, (key,))
        found = None
        if isinstance(vision, dict):
            for cand in candidates:
                if cand not in vision:
                    continue
                entry = vision[cand]
                if isinstance(entry, dict):
                    for field in ("color", "rgb"):
                        if field in entry and entry[field] is not None:
                            found = entry[field]
                            break
                elif entry is not None:
                    found = entry
                if found is not None:
                    break
        if found is None and isinstance(images_flat, dict):
            for cand in candidates:
                if cand in images_flat and images_flat[cand] is not None:
                    found = images_flat[cand]
                    break
        if found is None:
            raise KeyError(f"Missing camera '{key}' (tried {candidates}) in RoboDojo observation")
        out[key] = ensure_hwc_uint8(found)
    return out
