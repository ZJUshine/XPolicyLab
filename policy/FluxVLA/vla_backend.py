"""Low-level VLA execution backend forwarding subtask-conditioned obs to an XPolicyLab VLA server."""

from __future__ import annotations

import copy
from typing import Any
import uuid

from .protocol import STATUS_KEY


def _prepare_vla_obs(raw_obs: dict[str, Any], subtask_instruction: str) -> dict[str, Any]:
    """Create a shallow copy of RoboDojo obs with ``instruction`` set to the chosen subtask."""
    obs = dict(raw_obs)
    obs["instruction"] = str(subtask_instruction)
    extra = raw_obs.get("additional_info")
    if isinstance(extra, dict) and STATUS_KEY in extra:
        cleaned = {k: v for k, v in extra.items() if k != STATUS_KEY}
        obs["additional_info"] = cleaned
    return obs


def _slice_chunk(chunk: Any, execute_horizon: int) -> Any:
    if execute_horizon <= 0:
        return chunk
    if hasattr(chunk, "__len__") and len(chunk) > execute_horizon:
        return chunk[:execute_horizon]
    return chunk


class WsVlaBackend:
    """Calls a persistent XPolicyLab WebSocket VLA server (e.g. Pi_05 / GR00T_N17 / LingBot_VLA)."""

    def __init__(
        self,
        url: str,
        *,
        connect_timeout_s: float = 30.0,
        request_timeout_s: float = 120.0,
        ws_ping_interval_s: float = 20.0,
        ws_ping_timeout_s: float = 60.0,
    ):
        url = (url or "").strip()
        if not url:
            raise ValueError(
                "FLUXVLA_VLA_URL (deploy.yml `vla_url`) is required: point it at a running "
                "XPolicyLab low-level VLA server (e.g. ws://127.0.0.1:18600)."
            )
        if not url.startswith(("ws://", "wss://")):
            url = f"ws://{url}"
        self.url = url
        self.connect_timeout_s = float(connect_timeout_s)
        self.request_timeout_s = float(request_timeout_s)
        self.ws_ping_interval_s = float(ws_ping_interval_s)
        self.ws_ping_timeout_s = float(ws_ping_timeout_s)
        self._client: Any | None = None
        self._evaluation_id = f"fluxvla-{uuid.uuid4().hex[:12]}"
        self._trial_seq = 0

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        from XPolicyLab.client_server.ws.model_client import WsModelClient

        self._client = WsModelClient(
            url=self.url,
            evaluation_id=self._evaluation_id,
            trial_id=f"trial-{self._trial_seq}",
            ws_ping_interval_s=self.ws_ping_interval_s,
            ws_ping_timeout_s=self.ws_ping_timeout_s,
            connect_timeout_s=self.connect_timeout_s,
            request_timeout_s=self.request_timeout_s,
        )
        return self._client

    def reset(self) -> None:
        self._trial_seq += 1
        client = self._ensure_client()
        client.trial_id = f"trial-{self._trial_seq}"
        client.call(func_name="reset")

    def infer(self, raw_obs: dict[str, Any], subtask_instruction: str, *, execute_horizon: int = 0) -> Any:
        client = self._ensure_client()
        obs = _prepare_vla_obs(raw_obs, subtask_instruction)
        client.call(func_name="update_obs", obs=obs)
        chunk = client.call(func_name="get_action")
        return _slice_chunk(chunk, execute_horizon)

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None


class CallableVlaBackend:
    """In-process callable backend for unit tests or custom Python VLA wrappers."""

    def __init__(self, fn: Any):
        self._fn = fn
        self.resets = 0
        self.calls: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.resets += 1

    def infer(self, raw_obs: dict[str, Any], subtask_instruction: str, *, execute_horizon: int = 0) -> Any:
        obs = _prepare_vla_obs(raw_obs, subtask_instruction)
        self.calls.append({"instruction": subtask_instruction, "obs": copy.deepcopy(obs)})
        chunk = self._fn(obs, subtask_instruction)
        return _slice_chunk(chunk, execute_horizon)

    def close(self) -> None:
        pass
