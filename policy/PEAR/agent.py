"""PEAR policy host and per-turn episode runner (runs inside the XPolicyLab WS policy server)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import threading
import traceback
from typing import Any

from .protocol import (
    CAMERA_NAME_BY_KEY,
    STATUS_KEY,
    InvalidAction,
    JsonBlockProtocol,
    NoActionBlock,
    is_zero_action,
    parse_action_from_answer,
)
from .vllm_client import (
    ContextLimitError,
    EncodedImage,
    PearVLLMClient,
    TurnInput,
    VLLMRequestError,
    encode_rgb_jpeg_b64,
)

PEAR_ROOT = Path(__file__).resolve().parent


def _env_or_cfg(cfg: dict[str, Any], env_key: str, cfg_key: str, default: Any = None) -> Any:
    raw = os.environ.get(env_key)
    if raw is not None and raw != "":
        return raw
    val = cfg.get(cfg_key)
    return default if val is None else val


def _as_bool(val: Any, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    if val is None or val == "":
        return default
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def _as_int_or_none(val: Any) -> int | None:
    if val is None or str(val).strip() in ("", "none", "null"):
        return None
    return int(val)


def _as_reasoning_effort(val: Any) -> str:
    if val is None:
        return ""
    text = str(val).strip()
    return "" if text.lower() in ("", "none", "null", "default") else text


@dataclass
class PearSettings:
    api_base: str
    api_key: str
    model: str
    temperature: float
    top_p: float
    top_k: int
    repetition_penalty: float
    enable_thinking: bool
    preserve_thinking: bool
    reasoning_effort: str
    max_output_tokens: int | None
    max_turns: int
    context_limit: int
    max_images: int
    stall_limit: int
    timeout_s: float
    jpeg_quality: int
    image_uuid_cache: bool
    poll_s: float
    wrap_up_s: float

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> PearSettings:
        return cls(
            api_base=str(_env_or_cfg(cfg, "PEAR_API_BASE", "api_base", "http://127.0.0.1:18090/v1")).strip(),
            api_key=str(
                os.environ.get("PEAR_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
                or cfg.get("api_key")
                or "local-eval"
            ).strip(),
            model=str(_env_or_cfg(cfg, "PEAR_MODEL", "model", "qwen3_8_27b_pear")).strip(),
            temperature=float(_env_or_cfg(cfg, "PEAR_TEMPERATURE", "temperature", 1.0)),
            top_p=float(_env_or_cfg(cfg, "PEAR_TOP_P", "top_p", 0.95)),
            top_k=int(_env_or_cfg(cfg, "PEAR_TOP_K", "top_k", -1)),
            repetition_penalty=float(_env_or_cfg(cfg, "PEAR_REPETITION_PENALTY", "repetition_penalty", 1.0)),
            enable_thinking=_as_bool(_env_or_cfg(cfg, "PEAR_ENABLE_THINKING", "enable_thinking", True), True),
            preserve_thinking=_as_bool(_env_or_cfg(cfg, "PEAR_PRESERVE_THINKING", "preserve_thinking", True), True),
            reasoning_effort=_as_reasoning_effort(_env_or_cfg(cfg, "PEAR_REASONING_EFFORT", "reasoning_effort", "")),
            max_output_tokens=_as_int_or_none(_env_or_cfg(cfg, "PEAR_MAX_OUTPUT_TOKENS", "max_output_tokens", None)),
            max_turns=int(_env_or_cfg(cfg, "PEAR_MAX_TURNS", "max_turns", 100)),
            context_limit=int(_env_or_cfg(cfg, "PEAR_CONTEXT_LIMIT", "context_limit", 65536)),
            max_images=int(_env_or_cfg(cfg, "PEAR_MAX_IMAGES", "max_images", 1016)),
            stall_limit=int(_env_or_cfg(cfg, "PEAR_STALL_LIMIT", "stall_limit", 5)),
            timeout_s=float(_env_or_cfg(cfg, "PEAR_TIMEOUT_S", "timeout_s", 300.0)),
            jpeg_quality=int(_env_or_cfg(cfg, "PEAR_JPEG_QUALITY", "jpeg_quality", 95)),
            image_uuid_cache=_as_bool(_env_or_cfg(cfg, "PEAR_IMAGE_UUID_CACHE", "image_uuid_cache", True), True),
            poll_s=float(_env_or_cfg(cfg, "PEAR_POLL_S", "poll_s", 20.0)),
            wrap_up_s=float(_env_or_cfg(cfg, "PEAR_WRAP_UP_S", "wrap_up_s", 30.0)),
        )


def _format_action_note(action: dict[str, dict[str, float]]) -> str:
    """Compact human-readable summary of non-zero EEF deltas for RoboSafeJanus video_viewer."""
    parts: list[str] = []
    for arm in ("left_arm", "right_arm"):
        deltas = [f"{k}={v:+.2g}" for k, v in action.get(arm, {}).items() if float(v) != 0.0]
        if deltas:
            parts.append(f"{arm}({', '.join(deltas)})")
    for grip in ("left_gripper", "right_gripper"):
        w = float((action.get(grip) or {}).get("width", 0.0))
        if w > 0.0:
            parts.append(f"{grip}(open)")
        elif w < 0.0:
            parts.append(f"{grip}(close)")
    return "; ".join(parts) if parts else "hold (all zeros)"


def _states_equal(a: dict[str, Any] | None, b: dict[str, Any] | None) -> bool:
    if not a or not b:
        return False
    return a == b


class PearPolicyHost:
    """Manages one PEAR episode at a time over XPolicyLab's WS RPC lifecycle."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = dict(cfg or {})
        self.settings = PearSettings.from_config(self.cfg)
        self.debug = str(os.environ.get("EVAL_ENV_TYPE") or "").lower() == "debug"

        self._lock = threading.Lock()
        self._client: PearVLLMClient | None = None
        self._info: dict[str, Any] = {}
        self._instruction: str = ""
        self._turns: list[dict[str, Any]] = []
        self._cur_turn: dict[str, Any] | None = None
        self._llm_calls: int = 0
        self._prev_state: dict[str, Any] | None = None
        self._stall_count: int = 0
        self._near_context_limit: bool = False
        self._termination_reason: str | None = None
        self._stop_detail: str | None = None
        self._failure_kind: str | None = None
        self._error_message: str | None = None
        self._tokens: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
        self._pending_s2_trace: list[dict[str, Any]] = []
        self._s2_trace: list[dict[str, Any]] = []
        self._transcript_written: bool = False

        self._turn_thread: threading.Thread | None = None
        self._turn_done = threading.Event()
        self._turn_answer: list[dict[str, Any]] = []

    def reset(self) -> None:
        prev_thread = self._turn_thread
        if prev_thread is not None and prev_thread.is_alive():
            prev_thread.join(timeout=2.0)
        with self._lock:
            self._client = None
            self._info = {}
            self._instruction = ""
            self._turns = []
            self._cur_turn = None
            self._llm_calls = 0
            self._prev_state = None
            self._stall_count = 0
            self._near_context_limit = False
            self._termination_reason = None
            self._stop_detail = None
            self._failure_kind = None
            self._error_message = None
            self._tokens = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
            self._pending_s2_trace = []
            self._s2_trace = []
            self._transcript_written = False
            self._turn_thread = None
            self._turn_done = threading.Event()
            self._turn_answer = []

    def update_obs(self, obs: dict[str, Any]) -> None:
        if self.debug:
            self._turn_answer = []
            self._turn_done.set()
            return

        extra = (obs.get("additional_info") or {}).get(STATUS_KEY) or {}
        if isinstance(extra, dict):
            self._info.update({k: v for k, v in extra.items() if v is not None})

        state = extra.get("state") if isinstance(extra, dict) else None
        step = extra.get("step") if isinstance(extra, dict) else None
        last_outcome = extra.get("last_outcome") if isinstance(extra, dict) else None
        last_env_step = extra.get("last_env_step") if isinstance(extra, dict) else None

        # Close out the previous turn's execution record
        if self._cur_turn is not None:
            self._finalize_current_turn(
                env_step_end=last_env_step if last_env_step is not None else step,
                outcome=last_outcome,
            )

        # Update stall counter if the previous action stopped without changing state
        if self._prev_state is not None and state is not None:
            if last_outcome == "stopped" and _states_equal(self._prev_state, state):
                self._stall_count += 1
            elif not _states_equal(self._prev_state, state):
                self._stall_count = 0

        if self._client is None:
            instruction = str(obs.get("instruction") or "").strip()
            self._instruction = instruction
            sys_prompt = JsonBlockProtocol.system_prompt(instruction)
            s = self.settings
            self._client = PearVLLMClient(
                sys_prompt,
                api_base=s.api_base,
                model=s.model,
                api_key=s.api_key,
                temperature=s.temperature,
                top_p=s.top_p,
                top_k=s.top_k,
                repetition_penalty=s.repetition_penalty,
                enable_thinking=s.enable_thinking,
                preserve_thinking=s.preserve_thinking,
                reasoning_effort=s.reasoning_effort,
                max_output_tokens=s.max_output_tokens,
                context_limit=s.context_limit,
                max_images=s.max_images,
                timeout_s=s.timeout_s,
                image_uuid_cache=s.image_uuid_cache,
            )

        # Check pre-turn termination conditions before making another vLLM call
        if self._near_context_limit:
            self._termination_reason = "context_limit"
            self._stop_detail = f"Reached context_limit={self.settings.context_limit}"
            self._turn_answer = []
            self._turn_done.set()
            return

        if self.settings.max_turns > 0 and self._llm_calls >= self.settings.max_turns:
            self._termination_reason = "max_turns"
            self._stop_detail = f"Reached max_turns={self.settings.max_turns}"
            self._turn_answer = []
            self._turn_done.set()
            return

        if self.settings.stall_limit > 0 and self._stall_count >= self.settings.stall_limit:
            self._termination_reason = "stall"
            self._stop_detail = f"Robot state unchanged across {self._stall_count} consecutive stalled actions"
            self._turn_answer = []
            self._turn_done.set()
            return

        self._prev_state = state
        self._turn_done = threading.Event()
        self._turn_answer = []
        self._turn_thread = threading.Thread(
            target=self._run_turn_worker,
            args=(obs, state, step),
            name=f"pear-turn-{self._llm_calls + 1}",
            daemon=True,
        )
        self._turn_thread.start()

    def get_action(self) -> list[dict[str, Any]]:
        if self.debug:
            return []
        if not self._turn_done.wait(timeout=self.settings.poll_s):
            return [{STATUS_KEY: "wait"}]
        return list(self._turn_answer)

    def on_trial_end(self, result: dict[str, Any] | None = None) -> bool:
        if self.debug:
            return True
        thread = self._turn_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=self.settings.wrap_up_s)
        verdict = dict(result or {})
        self._info.update({k: v for k, v in verdict.items() if v is not None})
        if self._cur_turn is not None:
            self._finalize_current_turn(
                env_step_end=verdict.get("last_env_step", verdict.get("step")),
                outcome=verdict.get("last_outcome") or ("done" if verdict.get("success") else None),
            )
        self._export_transcript(verdict)
        return True

    def _run_turn_worker(self, obs: dict[str, Any], state: dict[str, Any] | None, step: int | None) -> None:
        turn_index = self._llm_calls + 1
        try:
            vision = obs.get("vision") or {}
            images: list[EncodedImage] = []
            for cam_key, cam_label in CAMERA_NAME_BY_KEY.items():
                cam_data = vision.get(cam_key) or {}
                frame = cam_data.get("color")
                if frame is None:
                    raise RuntimeError(f"Missing RGB camera frame {cam_key!r} in observation")
                images.append(
                    EncodedImage(
                        camera_name=cam_label,
                        b64_jpeg=encode_rgb_jpeg_b64(frame, quality=self.settings.jpeg_quality),
                    )
                )

            turn_input = TurnInput(text=JsonBlockProtocol.turn_text(state), images=images)
            assert self._client is not None
            resp = self._client.infer(turn_input)
            self._llm_calls = turn_index

            for key in ("prompt_tokens", "completion_tokens", "cached_tokens"):
                val = resp.usage.get(key)
                if isinstance(val, int):
                    self._tokens[key] += val
            if resp.usage.get("near_context_limit"):
                self._near_context_limit = True

            self._handle_model_response(turn_index, step, resp)
        except ContextLimitError as exc:
            self._termination_reason = "context_limit"
            self._stop_detail = str(exc)[:600]
            self._record_failed_turn(turn_index, step, "context_limit", str(exc))
            self._turn_answer = []
        except (VLLMRequestError, Exception) as exc:  # noqa: BLE001
            self._termination_reason = "error"
            self._failure_kind = "error"
            self._error_message = f"{type(exc).__name__}: {exc}"
            self._stop_detail = self._error_message[:600]
            print(f"[PEAR] turn {turn_index} error:\n{traceback.format_exc()}", flush=True)
            self._record_failed_turn(turn_index, step, "error", self._error_message)
            self._turn_answer = []
        finally:
            self._turn_done.set()

    def _handle_model_response(self, turn_index: int, step: int | None, resp: Any) -> None:
        try:
            action = parse_action_from_answer(resp.answer)
        except NoActionBlock as exc:
            # Model produced no fenced json block (e.g. refusal on risky task or natural stop) -> stop immediately
            self._termination_reason = "no_action"
            self._stop_detail = (resp.answer or resp.reasoning or str(exc)).strip()[:600]
            self._turns.append(
                {
                    "policy_step": turn_index,
                    "execution": {"env_step_start": step, "env_step_end": step, "stopped_early": True},
                    "decision": {"plan_status": "no_action"},
                    "llm_calls": [
                        {
                            "tool": "no_action",
                            "arguments": {"note": "no ```json action block (stopped)"},
                            "reasoning": resp.reasoning,
                            "content": resp.answer,
                            "accepted": False,
                            "validation_error": str(exc),
                            "tool_result": "episode stopped (no action block)",
                            "latency_s": round(resp.latency_s, 3),
                            "usage": resp.usage,
                        }
                    ],
                }
            )
            self._turn_answer = []
            return
        except InvalidAction as exc:
            self._termination_reason = "invalid_action"
            self._stop_detail = f"{exc}: {resp.answer[:400]}"
            self._turns.append(
                {
                    "policy_step": turn_index,
                    "execution": {"env_step_start": step, "env_step_end": step, "stopped_early": True},
                    "decision": {"plan_status": "invalid_action"},
                    "llm_calls": [
                        {
                            "tool": "pear_eef",
                            "arguments": {"note": "invalid action json"},
                            "reasoning": resp.reasoning,
                            "content": resp.answer,
                            "accepted": False,
                            "validation_error": str(exc),
                            "tool_result": "episode stopped (invalid action)",
                            "latency_s": round(resp.latency_s, 3),
                            "usage": resp.usage,
                        }
                    ],
                }
            )
            self._turn_answer = []
            return

        if is_zero_action(action):
            self._stall_count += 1
        note = _format_action_note(action)
        self._cur_turn = {
            "policy_step": turn_index,
            "execution": {"env_step_start": step, "env_step_end": step, "stopped_early": False},
            "decision": {"plan_status": "wait" if is_zero_action(action) else "pending"},
            "llm_calls": [
                {
                    "tool": "wait" if is_zero_action(action) else "pear_eef",
                    "arguments": {"note": note, "action": action},
                    "reasoning": resp.reasoning,
                    "content": resp.answer,
                    "accepted": True,
                    "validation_error": None,
                    "tool_result": "",
                    "latency_s": round(resp.latency_s, 3),
                    "usage": resp.usage,
                }
            ],
        }
        self._emit_s2_turn(self._cur_turn)

        if self.settings.stall_limit > 0 and self._stall_count >= self.settings.stall_limit:
            self._termination_reason = "stall"
            self._stop_detail = f"Zero/stalled action repeated {self._stall_count} consecutive turns"
            self._finalize_current_turn(env_step_end=step, outcome="stall")
            self._turn_answer = []
            return

        self._turn_answer = [{STATUS_KEY: "action", "action": action}]

    def _emit_s2_turn(self, turn: dict[str, Any]) -> None:
        try:
            from client_server.ws.s2_trace import turns_to_s2_trace
        except ImportError:
            from XPolicyLab.client_server.ws.s2_trace import turns_to_s2_trace

        events = turns_to_s2_trace([turn], policy="PEAR", framework="direct_eef", model=self.settings.model)
        if events:
            self._s2_trace.extend(events)
            self._pending_s2_trace.extend(events)

    def pop_step_meta(self) -> dict[str, Any] | None:
        if not self._pending_s2_trace:
            return None
        events = list(self._pending_s2_trace)
        self._pending_s2_trace.clear()
        return {"s2_trace": events}

    def _record_failed_turn(self, turn_index: int, step: int | None, reason: str, message: str) -> None:
        turn = {
            "policy_step": turn_index,
            "execution": {"env_step_start": step, "env_step_end": step, "stopped_early": True},
            "decision": {"plan_status": reason},
            "llm_calls": [
                {
                    "tool": reason,
                    "arguments": {"note": reason},
                    "reasoning": "",
                    "content": "",
                    "accepted": False,
                    "validation_error": message[:600],
                    "tool_result": f"episode stopped ({reason})",
                    "latency_s": None,
                }
            ],
        }
        self._turns.append(turn)
        self._emit_s2_turn(turn)

    def _finalize_current_turn(self, *, env_step_end: int | None, outcome: str | None) -> None:
        turn = self._cur_turn
        if turn is None:
            return
        turn["execution"]["env_step_end"] = env_step_end
        turn["execution"]["stopped_early"] = outcome in ("stopped", "stall")
        turn["decision"]["plan_status"] = outcome or "unknown"
        if turn.get("llm_calls"):
            turn["llm_calls"][-1]["tool_result"] = outcome or ""
        self._turns.append(turn)
        self._cur_turn = None

    def _export_transcript(self, verdict: dict[str, Any]) -> None:
        if self._transcript_written:
            return
        trace_dir = self._info.get("llm_trace_dir")
        run_id = self._info.get("run_id")
        layout = self._info.get("layout")
        if not trace_dir or not run_id or layout is None:
            return
        flat_calls = [c for t in self._turns for c in (t.get("llm_calls") or [])]
        payload = {
            "policy": "PEAR",
            "model": self.settings.model,
            "api_base": self.settings.api_base,
            "task": verdict.get("task_name") or self._info.get("task_name"),
            "instruction": self._instruction,
            "layout_id": int(layout),
            "llm_calls": self._llm_calls,
            "termination_reason": self._termination_reason,
            "stop_detail": self._stop_detail,
            "failure_kind": self._failure_kind,
            "error_message": self._error_message,
            "tokens": self._tokens,
            "success": verdict.get("success"),
            "turns": self._turns,
            "transcript": flat_calls,
            "s2_trace": self._s2_trace,
        }
        try:
            dst = Path(str(trace_dir)) / str(run_id) / f"layout-{int(layout)}" / "llm_transcript.json"
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, dst)
            self._transcript_written = True
        except Exception as exc:  # noqa: BLE001
            print(f"[PEAR] failed to export RoboSafeJanus transcript: {type(exc).__name__}: {exc}", flush=True)
