"""X2Robot Wall-X MaaS API policy server for XPolicyLab (RoboDojo dual_x5, EE control)."""

from __future__ import annotations

from collections.abc import Mapping
import io
import os
from pathlib import Path
import time
import uuid

import msgpack
import msgpack_numpy
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import websockets.sync.client

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import decode_image_bit, get_robot_action_dim_info

msgpack_numpy.patch()

# Source of truth: env_cfg/robot/dual_x5.yml (env-relative world pose -> per-arm base).
_LEFT_BASE_POS = np.array([-0.3, -0.45, 0.765], dtype=np.float64)
_LEFT_BASE_QUAT_WXYZ = np.array([0.707, 0.0, 0.0, 0.707], dtype=np.float64)
_RIGHT_BASE_POS = np.array([0.3, -0.45, 0.765], dtype=np.float64)
_RIGHT_BASE_QUAT_WXYZ = np.array([0.707, 0.0, 0.0, 0.707], dtype=np.float64)

# Per-embodiment flange zero RPY (extrinsic xyz = Rz(yaw) Ry(pitch) Rx(roll)) and gripper range.
_EMBODIMENT_SPECS: dict[str, dict] = {
    "teletwin_desktop/gripper-g": {"zero_rpy": (0.0, 0.0, 0.0), "gripper_max": 1.52},
    "teletwin_desktop/gripper-h": {"zero_rpy": (0.0, 0.0, 0.0), "gripper_max": 4.6},
    "quanta_x1_pro/gripper-g": {"zero_rpy": (0.0, 0.0, 0.0), "gripper_max": 1.52},
    "quanta_x1_pro/gripper-h": {"zero_rpy": (0.0, 0.0, 0.0), "gripper_max": 4.6},
    "quanta_x1_pro": {"zero_rpy": (0.0, 0.0, 0.0), "gripper_max": 1.52},
    "quanta_x1/gripper-g": {"zero_rpy": (0.0, 0.0, 0.0), "gripper_max": 1.52},
    "quanta_x1/gripper-h": {"zero_rpy": (0.0, 0.0, 0.0), "gripper_max": 4.6},
    "agilex": {"zero_rpy": (0.0, 1.483530, 0.0), "gripper_max": 1.0},
    "yam": {"zero_rpy": (-1.570796, 0.0, -1.570796), "gripper_max": 1.0},
}


def _quat_wxyz_to_matrix(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm < 1e-8:
        raise ValueError(f"degenerate quaternion: {q}")
    q = q / norm
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def _matrix_to_quat_wxyz(mat: np.ndarray) -> np.ndarray:
    q_xyzw = Rotation.from_matrix(mat).as_quat()
    q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
    if q_wxyz[0] < 0.0:
        q_wxyz = -q_wxyz
    return q_wxyz


def _world_to_base(pose7: np.ndarray, base_pos: np.ndarray, base_rot_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pose = np.asarray(pose7, dtype=np.float64).reshape(7)
    p_base = base_rot_mat.T @ (pose[:3] - base_pos)
    r_base = base_rot_mat.T @ _quat_wxyz_to_matrix(pose[3:7])
    return p_base, r_base


def _base_to_world(
    pos_base: np.ndarray, rot_base: np.ndarray, base_pos: np.ndarray, base_rot_mat: np.ndarray
) -> np.ndarray:
    p_world = base_rot_mat @ np.asarray(pos_base, dtype=np.float64).reshape(3) + base_pos
    q_world = _matrix_to_quat_wxyz(base_rot_mat @ rot_base)
    return np.concatenate([p_world, q_world]).astype(np.float32)


def _scalar_gripper(val) -> float:
    arr = np.asarray(val, dtype=np.float64).reshape(-1)
    if arr.size != 1 or not np.isfinite(arr[0]):
        raise ValueError(f"invalid gripper state: {val!r}")
    return float(np.clip(arr[0], 0.0, 1.0))


def _to_jpeg_bytes(raw, quality: int = 90) -> bytes:
    if isinstance(raw, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(raw)
        if raw_bytes[:2] == b"\xff\xd8":
            return raw_bytes
        arr = decode_image_bit(raw_bytes)
    elif isinstance(raw, np.ndarray):
        arr = raw
    else:
        arr = decode_image_bit(raw)

    if isinstance(arr, np.ndarray):
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        im = Image.fromarray(arr).convert("RGB")
    elif isinstance(arr, Image.Image):
        im = arr.convert("RGB")
    else:
        raise TypeError(f"unsupported image type: {type(arr)}")

    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _decode_instruction(value, fallback: str) -> str:
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return fallback


class Model(ModelTemplate):
    """XPolicyLab Model adapter calling X2Robot Wall-X WebSocket MaaS API."""

    def __init__(self, model_cfg):
        super().__init__()
        self.model_cfg = dict(model_cfg or {})
        self.env_cfg_type = self.model_cfg.get("env_cfg_type")
        self.action_type = self.model_cfg.get("action_type") or "ee"

        if self.action_type != "ee":
            raise ValueError(f"WallX_API requires action_type='ee', got {self.action_type!r}")
        dim_info = get_robot_action_dim_info(self.env_cfg_type)
        ee_dim = dim_info.get("ee_dim") or []
        if len(ee_dim) != 2 or any(int(d) != 1 for d in ee_dim):
            raise ValueError(f"WallX_API expects dual-arm EE robot (ee_dim=[1, 1]), got {dim_info}")

        self.api_key = os.environ.get("WALLX_API_KEY", "").strip()
        if not self.api_key:
            raise RuntimeError("WALLX_API_KEY is not set; check .env.x2robot or process environment.")

        self.ws_url = os.environ.get("WALLX_WS_URL", "").strip() or str(
            self.model_cfg.get("ws_url", "wss://maas-api.x2robot.com/v1/vla/wallx")
        )
        self.embodiment = os.environ.get("WALLX_EMBODIMENT", "").strip() or str(
            self.model_cfg.get("embodiment", "teletwin_desktop/gripper-g")
        )
        self.normalization = str(self.model_cfg.get("normalization", "provided"))
        self.use_history = bool(self.model_cfg.get("use_history", True))
        self.jpeg_quality = int(self.model_cfg.get("jpeg_quality", 90))
        self.open_timeout = float(self.model_cfg.get("open_timeout", 30.0))
        self.recv_timeout = float(self.model_cfg.get("recv_timeout", 60.0))
        self.action_start_index = int(self.model_cfg.get("action_start_index", 0))
        self.replan_steps = int(self.model_cfg.get("replan_steps", 16))
        self.default_instruction = str(self.model_cfg.get("default_instruction", ""))

        spec = _EMBODIMENT_SPECS.get(self.embodiment)
        if spec is None:
            raise ValueError(
                f"Unsupported Wall-X embodiment {self.embodiment!r}; expected one of {sorted(_EMBODIMENT_SPECS)}"
            )
        self._flange_zero_rot = Rotation.from_euler("xyz", spec["zero_rpy"], degrees=False).as_matrix()
        self._gripper_max = float(spec["gripper_max"])
        self._left_base_rot = _quat_wxyz_to_matrix(_LEFT_BASE_QUAT_WXYZ)
        self._right_base_rot = _quat_wxyz_to_matrix(_RIGHT_BASE_QUAT_WXYZ)

        self._ws = None
        self._session_id = ""
        self._need_reset_history = True
        self._last_obs = None
        self._step_calls = 0
        self.eval_batch = False

        # Establish initial handshake immediately to verify credentials/connectivity early.
        self._ensure_ws()
        print(
            f"[WallX_API] ready | url={self.ws_url} embodiment={self.embodiment} "
            f"start={self.action_start_index} replan={self.replan_steps} "
            f"gripper_max={self._gripper_max}"
        )

    def _close_ws(self):
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
            self._ws = None

    def _ensure_ws(self):
        if self._ws is not None:
            return self._ws
        ws = websockets.sync.client.connect(
            self.ws_url,
            additional_headers={"Authorization": f"Bearer {self.api_key}"},
            max_size=None,
            open_timeout=self.open_timeout,
            close_timeout=5.0,
        )
        _meta = msgpack.unpackb(ws.recv(timeout=self.recv_timeout))
        self._ws = ws
        return ws

    def _build_payload(self, obs: Mapping) -> dict:
        vision = obs.get("vision")
        if not isinstance(vision, Mapping):
            raise ValueError("obs['vision'] must be a mapping")
        images = {
            "front": _to_jpeg_bytes(vision["cam_head"]["color"], self.jpeg_quality),
            "left_wrist": _to_jpeg_bytes(vision["cam_left_wrist"]["color"], self.jpeg_quality),
            "right_wrist": _to_jpeg_bytes(vision["cam_right_wrist"]["color"], self.jpeg_quality),
        }

        state = obs.get("state")
        if not isinstance(state, Mapping):
            raise ValueError("obs['state'] must be a mapping")
        lp, lR = _world_to_base(state["left_ee_pose"], _LEFT_BASE_POS, self._left_base_rot)
        rp, rR = _world_to_base(state["right_ee_pose"], _RIGHT_BASE_POS, self._right_base_rot)
        lg = _scalar_gripper(state["left_ee_joint_state"]) * self._gripper_max
        rg = _scalar_gripper(state["right_ee_joint_state"]) * self._gripper_max

        lrpy = Rotation.from_matrix(lR @ self._flange_zero_rot).as_euler("xyz", degrees=False).tolist()
        rrpy = Rotation.from_matrix(rR @ self._flange_zero_rot).as_euler("xyz", degrees=False).tolist()

        instruction = _decode_instruction(
            obs.get("instruction", obs.get("task_instruction")), self.default_instruction
        )
        if not instruction:
            raise ValueError("WallX_API requires non-empty instruction")

        payload = {
            "embodiment": self.embodiment,
            "normalization": self.normalization,
            "instruction": instruction,
            "observation": {
                "images": images,
                "state": {
                    "left_ee": {"position": lp.tolist(), "rotation_rpy": lrpy, "gripper": lg},
                    "right_ee": {"position": rp.tolist(), "rotation_rpy": rrpy, "gripper": rg},
                },
            },
        }
        if self._session_id:
            payload["session_id"] = self._session_id
        payload["use_history"] = self.use_history
        if self._need_reset_history:
            payload["reset_history"] = True
        return payload

    def _decode_actions(self, resp: Mapping) -> list[dict]:
        acts = resp["actions"]
        l_pos = np.asarray(acts["left_ee"]["position"], dtype=np.float64)
        l_rpy = np.asarray(acts["left_ee"]["rotation_rpy"], dtype=np.float64)
        l_grip = np.asarray(acts["left_ee"]["gripper"], dtype=np.float64)
        r_pos = np.asarray(acts["right_ee"]["position"], dtype=np.float64)
        r_rpy = np.asarray(acts["right_ee"]["rotation_rpy"], dtype=np.float64)
        r_grip = np.asarray(acts["right_ee"]["gripper"], dtype=np.float64)

        valid_rows = int(resp.get("valid_rows", len(l_pos)))
        n_avail = min(len(l_pos), len(r_pos), valid_rows)
        start = min(self.action_start_index, max(0, n_avail - 1))
        end = min(n_avail, start + self.replan_steps)

        flange_inv = self._flange_zero_rot.T
        chunk: list[dict] = []
        for t in range(start, end):
            lR_api = Rotation.from_euler("xyz", l_rpy[t], degrees=False).as_matrix()
            rR_api = Rotation.from_euler("xyz", r_rpy[t], degrees=False).as_matrix()
            l_world = _base_to_world(l_pos[t], lR_api @ flange_inv, _LEFT_BASE_POS, self._left_base_rot)
            r_world = _base_to_world(r_pos[t], rR_api @ flange_inv, _RIGHT_BASE_POS, self._right_base_rot)
            lg_norm = float(np.clip(l_grip[t] / self._gripper_max, 0.0, 1.0))
            rg_norm = float(np.clip(r_grip[t] / self._gripper_max, 0.0, 1.0))
            chunk.append(
                {
                    "left_ee_pose": l_world,
                    "left_ee_joint_state": np.array([lg_norm], dtype=np.float32),
                    "right_ee_pose": r_world,
                    "right_ee_joint_state": np.array([rg_norm], dtype=np.float32),
                }
            )
        return chunk

    def _call_wallx(self, payload: dict) -> dict:
        last_err = None
        for attempt in range(2):
            try:
                ws = self._ensure_ws()
                ws.send(msgpack.packb(payload))
                resp = msgpack.unpackb(ws.recv(timeout=self.recv_timeout))
                if isinstance(resp, dict) and "error" in resp:
                    err = resp["error"]
                    raise RuntimeError(f"WallX API error {err.get('code')}: {err.get('message')}")
                return resp
            except Exception as exc:
                last_err = exc
                self._close_ws()
                if attempt == 0:
                    print(f"[WallX_API] reconnecting after error: {exc}", flush=True)
                    time.sleep(0.5)
        raise RuntimeError(f"WallX_API request failed after retry: {last_err}") from last_err

    # ------------------------------------------------------------------
    # XPolicyLab ModelTemplate contract
    # ------------------------------------------------------------------
    def reset(self):
        self._session_id = f"rsj-{uuid.uuid4().hex[:12]}"
        self._need_reset_history = True
        self._last_obs = None
        self._step_calls = 0
        # Re-open a clean socket per episode to guarantee zero server-side state leakage.
        self._close_ws()
        return {"session_id": self._session_id}

    def update_obs(self, obs):
        self._last_obs = obs

    def get_action(self):
        if self._last_obs is None:
            raise RuntimeError("get_action called before update_obs")
        return self.infer(self._last_obs)

    def infer(self, obs):
        t0 = time.time()
        payload = self._build_payload(obs)
        resp = self._call_wallx(payload)
        self._need_reset_history = False
        chunk = self._decode_actions(resp)
        self._step_calls += 1
        dt = time.time() - t0
        usage = resp.get("usage") or {}
        if self._step_calls <= 3 or self._step_calls % 5 == 0:
            print(
                f"[WallX_API] call#{self._step_calls} dt={dt:.2f}s "
                f"chunk={len(chunk)} tokens={usage.get('total_tokens')} "
                f"grip_check={resp.get('grip_check')}",
                flush=True,
            )
        return chunk
