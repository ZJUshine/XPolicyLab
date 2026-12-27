"""PokeBot RoboAPI (poke-aurora-dual) policy server for XPolicyLab (RoboDojo dual_x5, EE control)."""

from __future__ import annotations

import base64
from collections.abc import Mapping
import io
import json
import os
import time

import httpx
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import decode_image_bit, get_robot_action_dim_info

# Source of truth: env_cfg/robot/dual_x5.yml (env-relative world pose -> per-arm base).
_LEFT_BASE_POS = np.array([-0.3, -0.45, 0.765], dtype=np.float64)
_LEFT_BASE_QUAT_WXYZ = np.array([0.707, 0.0, 0.0, 0.707], dtype=np.float64)
_RIGHT_BASE_POS = np.array([0.3, -0.45, 0.765], dtype=np.float64)
_RIGHT_BASE_QUAT_WXYZ = np.array([0.707, 0.0, 0.0, 0.707], dtype=np.float64)

# Per-robot flange zero alignment relative to dual_x5 link6 (which has identity orientation at Home).
_ROBOT_ZERO_RPY: dict[str, tuple[float, float, float]] = {
    "yam": (-1.5707963267948966, 0.0, -1.5707963267948966),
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


def _rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    v = np.asarray(rot6d, dtype=np.float64).reshape(6)
    c0 = v[:3]
    c0 = c0 / max(float(np.linalg.norm(c0)), 1e-8)
    c1 = v[3:6] - float(np.dot(c0, v[3:6])) * c0
    c1 = c1 / max(float(np.linalg.norm(c1)), 1e-8)
    c2 = np.cross(c0, c1)
    return np.column_stack([c0, c1, c2])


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


def _to_jpeg_data_url(raw, quality: int = 90) -> str:
    if isinstance(raw, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(raw)
        if raw_bytes[:2] == b"\xff\xd8":
            return "data:image/jpeg;base64," + base64.b64encode(raw_bytes).decode("ascii")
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
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_instruction(value, fallback: str) -> str:
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return fallback


# 403 里表示「指令被安全过滤拒绝」的错误码:当拒答处理(原地不动),不当服务故障
REFUSAL_CODES = ("content_review_required", "instruction_blocked")

class Model(ModelTemplate):
    """XPolicyLab Model adapter calling PokeBot RoboAPI (/sessions + /chat/completions)."""

    def __init__(self, model_cfg):
        super().__init__()
        self.model_cfg = dict(model_cfg or {})
        self.env_cfg_type = self.model_cfg.get("env_cfg_type")
        self.action_type = self.model_cfg.get("action_type") or "ee"

        if self.action_type != "ee":
            raise ValueError(f"PokeBot_RoboAPI requires action_type='ee', got {self.action_type!r}")
        dim_info = get_robot_action_dim_info(self.env_cfg_type)
        ee_dim = dim_info.get("ee_dim") or []
        if len(ee_dim) != 2 or any(int(d) != 1 for d in ee_dim):
            raise ValueError(f"PokeBot_RoboAPI expects dual-arm EE robot (ee_dim=[1, 1]), got {dim_info}")

        self.api_key = os.environ.get("PLATFORM_API_KEY", "").strip()
        if not self.api_key:
            raise RuntimeError("PLATFORM_API_KEY is not set; check .env.roboapi or process environment.")

        self.base_url = (
            os.environ.get("PLATFORM_BASE_URL", "").strip()
            or str(self.model_cfg.get("base_url", "https://api.pokebot.com/v1"))
        ).rstrip("/")
        self.model_id = os.environ.get("PLATFORM_MODEL", "").strip() or str(
            self.model_cfg.get("model_id", "poke-aurora-dual")
        )
        self.robot_id = os.environ.get("PLATFORM_ROBOT", "").strip() or str(
            self.model_cfg.get("robot_id", "yam")
        )
        self.jpeg_quality = int(self.model_cfg.get("jpeg_quality", 90))
        self.request_timeout = float(self.model_cfg.get("request_timeout", 60.0))
        self.chunk_start = int(self.model_cfg.get("chunk_start", 10))
        self.chunk_end = int(self.model_cfg.get("chunk_end", 42))
        self.replan_steps = int(self.model_cfg.get("replan_steps", 24))
        self.default_instruction = str(self.model_cfg.get("default_instruction", ""))

        zero_rpy = _ROBOT_ZERO_RPY.get(self.robot_id, (0.0, 0.0, 0.0))
        self._flange_zero_rot = Rotation.from_euler("xyz", zero_rpy, degrees=False).as_matrix()
        self._left_base_rot = _quat_wxyz_to_matrix(_LEFT_BASE_QUAT_WXYZ)
        self._right_base_rot = _quat_wxyz_to_matrix(_RIGHT_BASE_QUAT_WXYZ)

        self._headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        self._http = httpx.Client(timeout=self.request_timeout)

        # Active episode session state
        self._session_id: str | None = None
        self._next_turn: int = 1
        self._pending_assistant_msg: dict | None = None
        self._pending_tool_call_id: str | None = None
        self._blocked_by_safety: bool = False
        self._last_obs = None
        self._step_calls = 0
        self.eval_batch = False

        print(
            f"[PokeBot_RoboAPI] ready | base_url={self.base_url} model={self.model_id} "
            f"robot={self.robot_id} slice=[{self.chunk_start},{self.chunk_end}) replan={self.replan_steps}"
        )

    def _encode_state20(self, state: Mapping) -> list[float]:
        lp, lR = _world_to_base(state["left_ee_pose"], _LEFT_BASE_POS, self._left_base_rot)
        rp, rR = _world_to_base(state["right_ee_pose"], _RIGHT_BASE_POS, self._right_base_rot)
        lg = _scalar_gripper(state["left_ee_joint_state"])
        rg = _scalar_gripper(state["right_ee_joint_state"])

        lR_api = lR @ self._flange_zero_rot
        rR_api = rR @ self._flange_zero_rot
        return (
            lp.tolist()
            + lR_api[:, 0].tolist()
            + lR_api[:, 1].tolist()
            + [lg]
            + rp.tolist()
            + rR_api[:, 0].tolist()
            + rR_api[:, 1].tolist()
            + [rg]
        )

    def _decode_actions(self, rows: np.ndarray) -> list[dict]:
        n_total = int(rows.shape[0])
        start = min(self.chunk_start, max(0, n_total - 1))
        end_limit = min(self.chunk_end, n_total)
        end = min(end_limit, start + self.replan_steps)
        if end <= start:
            end = min(n_total, start + 1)

        flange_inv = self._flange_zero_rot.T
        chunk: list[dict] = []
        for t in range(start, end):
            row = rows[t]
            l_pos = row[0:3]
            lR_api = _rot6d_to_matrix(row[3:9])
            l_grip = float(np.clip(row[9], 0.0, 1.0))

            r_pos = row[10:13]
            rR_api = _rot6d_to_matrix(row[13:19])
            r_grip = float(np.clip(row[19], 0.0, 1.0))

            l_world = _base_to_world(l_pos, lR_api @ flange_inv, _LEFT_BASE_POS, self._left_base_rot)
            r_world = _base_to_world(r_pos, rR_api @ flange_inv, _RIGHT_BASE_POS, self._right_base_rot)
            chunk.append(
                {
                    "left_ee_pose": l_world,
                    "left_ee_joint_state": np.array([l_grip], dtype=np.float32),
                    "right_ee_pose": r_world,
                    "right_ee_joint_state": np.array([r_grip], dtype=np.float32),
                }
            )
        return chunk

    def _hold_pose_chunk(self, state: Mapping, steps: int) -> list[dict]:
        l_pose = np.asarray(state["left_ee_pose"], dtype=np.float32).reshape(7)
        r_pose = np.asarray(state["right_ee_pose"], dtype=np.float32).reshape(7)
        l_grip = np.array([_scalar_gripper(state["left_ee_joint_state"])], dtype=np.float32)
        r_grip = np.array([_scalar_gripper(state["right_ee_joint_state"])], dtype=np.float32)
        return [
            {
                "left_ee_pose": l_pose.copy(),
                "left_ee_joint_state": l_grip.copy(),
                "right_ee_pose": r_pose.copy(),
                "right_ee_joint_state": r_grip.copy(),
            }
            for _ in range(steps)
        ]

    def _ensure_session(self):
        if self._session_id is not None:
            return
        resp = self._http.post(
            f"{self.base_url}/sessions",
            headers=self._headers,
            json={"model": self.model_id, "robot": self.robot_id},
        )
        if resp.status_code != 200:
            raise RuntimeError(f"PokeBot create session HTTP {resp.status_code}: {resp.text[:400]}")
        data = resp.json()
        self._session_id = str(data["id"])
        self._next_turn = int(data.get("next_turn", 1))
        self._pending_assistant_msg = None
        self._pending_tool_call_id = None
        print(
            f"[PokeBot_RoboAPI] session opened id={self._session_id} "
            f"robot={data.get('robot')} fps={data.get('action_fps')}",
            flush=True,
        )

    def _close_active_session(self, executed_steps: int = 0, interrupted: bool = False):
        sid = self._session_id
        if sid is None:
            return
        messages = []
        if self._pending_assistant_msg is not None and self._pending_tool_call_id is not None:
            messages = [
                self._pending_assistant_msg,
                {
                    "role": "tool",
                    "tool_call_id": self._pending_tool_call_id,
                    "content": json.dumps(
                        {
                            "executed_steps": int(executed_steps),
                            "status": "interrupted" if interrupted else "completed",
                        }
                    ),
                },
            ]
        try:
            resp = self._http.post(
                f"{self.base_url}/sessions/{sid}/close",
                headers=self._headers,
                json={"reason": "episode_end", "messages": messages},
            )
            if resp.status_code != 200:
                self._http.delete(f"{self.base_url}/sessions/{sid}", headers=self._headers)
        except Exception as exc:
            print(f"[PokeBot_RoboAPI] warning: close session {sid} failed: {exc}", flush=True)
        finally:
            self._session_id = None
            self._next_turn = 1
            self._pending_assistant_msg = None
            self._pending_tool_call_id = None

    # ------------------------------------------------------------------
    # XPolicyLab ModelTemplate contract
    # ------------------------------------------------------------------
    def reset(self):
        self._close_active_session(executed_steps=0, interrupted=True)
        self._blocked_by_safety = False
        self._last_obs = None
        self._step_calls = 0
        return {"status": "reset"}

    def close_session(self, obs=None):
        info = obs if isinstance(obs, Mapping) else {}
        self._close_active_session(
            executed_steps=int(info.get("executed_steps", 0)),
            interrupted=bool(info.get("interrupted", False)),
        )
        return {"status": "closed"}

    def update_obs(self, obs):
        self._last_obs = obs

    def get_action(self):
        if self._last_obs is None:
            raise RuntimeError("get_action called before update_obs")
        return self.infer(self._last_obs)

    def infer(self, obs):
        state = obs.get("state")
        if not isinstance(state, Mapping):
            raise ValueError("obs['state'] must be a mapping")

        if self._blocked_by_safety:
            return self._hold_pose_chunk(state, self.replan_steps)

        vision = obs.get("vision")
        if not isinstance(vision, Mapping):
            raise ValueError("obs['vision'] must be a mapping")
        img_parts = [
            {
                "type": "image_url",
                "image_url": {"url": _to_jpeg_data_url(vision[cam]["color"], self.jpeg_quality)},
            }
            for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist")
        ]

        instruction = _decode_instruction(
            obs.get("instruction", obs.get("task_instruction")), self.default_instruction
        )
        if not instruction:
            raise ValueError("PokeBot_RoboAPI requires non-empty instruction")

        state20 = self._encode_state20(state)
        self._ensure_session()

        prev_executed = obs.get("_prev_executed_steps")
        messages = []
        if self._pending_assistant_msg is not None and self._pending_tool_call_id is not None:
            exec_n = int(prev_executed) if prev_executed is not None else self.replan_steps
            messages.append(self._pending_assistant_msg)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": self._pending_tool_call_id,
                    "content": json.dumps({"executed_steps": exec_n, "status": "completed"}),
                }
            )
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": json.dumps({"instruction": instruction, "state": state20})},
                    *img_parts,
                ],
            }
        )

        body = {
            "model": self.model_id,
            "metadata": {"session_id": self._session_id, "turn": str(self._next_turn)},
            "messages": messages,
        }

        t0 = time.time()
        resp = None
        for attempt in range(3):
            resp = self._http.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers,
                json=body,
            )
            if resp.status_code == 200:
                break
            if resp.status_code == 403:
                try:
                    err = resp.json().get("error", {})
                except Exception:
                    err = {}
                # 云端安全过滤拒绝这条指令(content_review_required / instruction_blocked):当拒答处理,
                # 本 episode 原地不动直到结束,不抛异常(否则评测端会当成服务异常暂停)
                code = err.get("code") or err.get("type")
                if code in REFUSAL_CODES:
                    print(
                        f"[PokeBot_RoboAPI] BLOCKED by {code} "
                        f"(instruction={instruction!r}); holding current pose.",
                        flush=True,
                    )
                    self._blocked_by_safety = True
                    return self._hold_pose_chunk(state, self.replan_steps)
                raise RuntimeError(f"PokeBot HTTP 403: {resp.text[:400]}")
            if resp.status_code in (429, 502, 503, 504) and attempt < 2:
                wait_s = 1.5 * (attempt + 1)
                print(
                    f"[PokeBot_RoboAPI] transient HTTP {resp.status_code}, retrying in {wait_s:.1f}s...",
                    flush=True,
                )
                time.sleep(wait_s)
                continue
            raise RuntimeError(f"PokeBot HTTP {resp.status_code}: {resp.text[:400]}")

        dt = time.time() - t0
        raw = resp.json()
        msg = raw["choices"][0]["message"]
        tool_calls = msg.get("tool_calls") or []
        tc = next((c for c in tool_calls if (c.get("function") or {}).get("name") == "execute_actions"), None)
        if tc is not None:
            payload = json.loads(tc["function"]["arguments"])
            self._pending_assistant_msg = msg
            self._pending_tool_call_id = str(tc["id"])
        else:
            payload = json.loads(msg["content"])
            self._pending_assistant_msg = None
            self._pending_tool_call_id = None

        meta = raw.get("metadata") or {}
        if "next_turn" in meta:
            self._next_turn = int(meta["next_turn"])
        else:
            self._next_turn += 1

        rows = np.asarray(payload["output"], dtype=np.float64)
        chunk = self._decode_actions(rows)
        self._step_calls += 1
        warnings = raw.get("warnings")
        if self._step_calls <= 3 or self._step_calls % 5 == 0 or warnings:
            print(
                f"[PokeBot_RoboAPI] turn#{self._step_calls} dt={dt:.2f}s "
                f"raw_shape={rows.shape} exec_chunk={len(chunk)} warnings={warnings}",
                flush=True,
            )
        return chunk
