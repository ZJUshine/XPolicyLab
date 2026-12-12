"""Camera allowlist extraction and sensor-only visual change diagnostics.

Aligned with FluxVLA's VisualChangeObserver: visual motion is an advisory
scheduling signal only, never a semantic progress or task success verifier.
No simulator predicates, rewards, object poses, or success flags are read.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import io
import math
from typing import Any

import numpy as np
from PIL import Image

CAMERA_ALIASES: dict[str, tuple[str, ...]] = {
    "cam_high": ("cam_high", "cam_head", "head_camera", "top_camera"),
    "cam_head": ("cam_head", "cam_high", "head_camera", "top_camera"),
    "cam_left_wrist": ("cam_left_wrist", "left_camera", "left_wrist", "wrist_left"),
    "cam_right_wrist": ("cam_right_wrist", "right_camera", "right_wrist", "wrist_right"),
}


def _to_hwc_uint8(raw: Any, key: str) -> np.ndarray:
    if isinstance(raw, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(bytes(raw))) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
    if hasattr(raw, "detach"):
        raw = raw.detach().cpu().numpy()
    arr = np.asarray(raw)
    if arr.ndim != 3 or not arr.size:
        raise ValueError(f"{key} must be a nonempty 3D RGB image, got shape {arr.shape}")
    if arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.shape[-1] != 3:
        raise ValueError(f"{key} must have 3 RGB channels, got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.floating):
        if float(np.nanmax(arr)) <= 1.0 + 1e-6:
            arr = np.clip(arr, 0.0, 1.0) * 255.0
        else:
            arr = np.clip(arr, 0.0, 255.0)
        arr = arr.astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _lookup_camera(observation: Mapping[str, Any], key: str) -> Any:
    candidates = CAMERA_ALIASES.get(key, (key,))
    for container_key in ("vision", "images"):
        container = observation.get(container_key)
        if not isinstance(container, Mapping):
            continue
        for alias in candidates:
            if alias not in container:
                continue
            entry = container[alias]
            if isinstance(entry, Mapping):
                for img_key in ("color", "rgb", "image"):
                    if img_key in entry and entry[img_key] is not None:
                        return entry[img_key]
            elif entry is not None:
                return entry
    for alias in candidates:
        if alias in observation and observation[alias] is not None:
            entry = observation[alias]
            if isinstance(entry, Mapping):
                for img_key in ("color", "rgb", "image"):
                    if img_key in entry and entry[img_key] is not None:
                        return entry[img_key]
            else:
                return entry
    return None


def extract_camera_images(
    observation: Mapping[str, Any],
    image_keys: Sequence[str],
    *,
    strict: bool = True,
) -> dict[str, np.ndarray]:
    """Extract only allowlisted RGB uint8 HWC frames from a raw observation.

    No simulator truth, rewards, predicates, or auxiliary metadata are copied.
    """
    if not image_keys:
        raise ValueError("image_keys must be a nonempty sequence of camera names")
    images: dict[str, np.ndarray] = {}
    missing: list[str] = []
    for key in image_keys:
        raw = _lookup_camera(observation, key)
        if raw is None:
            missing.append(key)
            continue
        images[key] = _to_hwc_uint8(raw, key)
    if missing and strict:
        raise KeyError(f"Missing required planner cameras: {missing}")
    if not images:
        raise KeyError(f"No planner cameras found in observation for keys: {list(image_keys)}")
    return images


class VisualChangeObserver:
    """Compare downsampled camera thumbnails after acknowledged execution."""

    def __init__(
        self,
        image_keys: Sequence[str],
        threshold: float = 0.01,
        thumbnail_size: int = 32,
    ) -> None:
        keys = tuple(image_keys)
        if not keys or any(not isinstance(k, str) or not k for k in keys) or len(set(keys)) != len(keys):
            raise ValueError("image_keys must name distinct RGB cameras")
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
            raise ValueError("visual threshold must be finite")
        if not 0.0 < float(threshold) < 1.0:
            raise ValueError("visual threshold must be between 0 and 1")
        if type(thumbnail_size) is not int or thumbnail_size < 1:
            raise ValueError("thumbnail_size must be a positive integer")
        self.image_keys = keys
        self.threshold = float(threshold)
        self.size = thumbnail_size
        self.previous: dict[str, np.ndarray] | None = None
        self.previous_id: int | None = None
        self.images: dict[str, np.ndarray] = {}

    def reset(self) -> None:
        self.previous = None
        self.previous_id = None
        self.images = {}

    def observe(
        self,
        camera_images: Mapping[str, np.ndarray],
        observation_id: int,
        *,
        executed: bool,
    ) -> dict[str, Any]:
        current: dict[str, np.ndarray] = {}
        self.images = {}
        for key in self.image_keys:
            if key not in camera_images:
                continue
            value = _to_hwc_uint8(camera_images[key], key)
            pil = Image.fromarray(value)
            thumb = pil.resize((self.size, self.size))
            current[key] = np.asarray(thumb, dtype=np.float32) / 255.0
            pil.thumbnail((256, 256))
            self.images[key] = np.asarray(pil, dtype=np.uint8).copy()
        if not current:
            raise ValueError(f"None of {self.image_keys} present in camera_images")

        differences: dict[str, float] = {}
        if self.previous is not None and executed:
            for key, arr in current.items():
                if key in self.previous:
                    differences[key] = float(np.abs(arr - self.previous[key]).mean())

        if differences:
            state = "changed" if any(v >= self.threshold for v in differences.values()) else "no_observed_change"
        else:
            state = "unknown"

        evidence = {
            "state": state,
            "from_observation_id": self.previous_id,
            "to_observation_id": observation_id,
            "observed_after_execution": bool(executed),
            "camera_mean_absolute_change": differences,
            "semantic_progress": "unknown",
            "completion": "unknown",
        }
        self.previous = current
        self.previous_id = observation_id
        return evidence
