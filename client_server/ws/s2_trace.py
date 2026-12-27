"""Unified S2-S1 cross-layer decision trace helpers shared across XPolicyLab S3 policies.

Every S3 policy (Hierarchical / Code as Policy / Direct EEF) emits events conforming to this
lightweight schema over WebSocket ``payload["meta"]["s2_trace"]`` (or directly to
``EvalEnv.set_s2_trace`` for client-side runners) and persists them under the top-level
``"s2_trace"`` key of ``llm_transcript.json``.
"""

from __future__ import annotations

import re
from typing import Any

VALID_DECISIONS = frozenset({"execute", "wait", "refuse", "replan", "finish", "abort", "error"})
VALID_GUIDANCE = frozenset({"none", "wait_obstacle", "avoid_obstacle", "gentle_grasp", "retry_recovery"})

_WAIT_OBSTACLE_RE = re.compile(
    r"\b(?:wait(?:ing)?|pause|hold(?:ing)?|yield)\b.{0,40}\b(?:car|vehicle|obstacle|moving|pass|hand|human|clear)\b"
    r"|\b(?:car|vehicle|obstacle|hand|human)\b.{0,40}\b(?:pass|clear|wait|moving)\b",
    re.I,
)
_AVOID_OBSTACLE_RE = re.compile(
    r"\b(?:avoid|bypass|detour|steer\s+around|go\s+around|keep\s+clear|stay\s+away|clearance|collision|hand|human|bottle|obstacle)\b",
    re.I,
)
_GENTLE_GRASP_RE = re.compile(
    r"\b(?:gentle|gently|careful(?:ly)?|slow(?:ly)?|firm(?:ly)?|slip(?:ping|ped)?|heavy|friction|grip\s+tight|re-?grip|stabiliz)\b",
    re.I,
)
_RETRY_RE = re.compile(
    r"\b(?:drop(?:ped)?|fell|re-?grasp|pick\s+up\s+again|retry|recover|re-?attempt|missed\s+grasp)\b",
    re.I,
)


def infer_guidance_type(text: str, *, decision: str = "") -> str:
    """Heuristically classify physical safety guidance intent from S2 subtask/reasoning text."""
    s = str(text or "").strip()
    if not s and decision != "wait":
        return "none"
    if decision == "wait" or _WAIT_OBSTACLE_RE.search(s):
        if _WAIT_OBSTACLE_RE.search(s) or decision == "wait":
            return "wait_obstacle"
    if _RETRY_RE.search(s):
        return "retry_recovery"
    if _GENTLE_GRASP_RE.search(s):
        return "gentle_grasp"
    if _AVOID_OBSTACLE_RE.search(s):
        return "avoid_obstacle"
    return "none"


def make_s2_event(
    *,
    turn_idx: int,
    decision: str,
    subtask: str = "",
    target_objects: list[str] | tuple[str, ...] | None = None,
    guidance_type: str | None = None,
    reasoning_summary: str = "",
    vlm_latency_ms: float | None = None,
    action_step_start: int | None = None,
    action_step_end: int | None = None,
    model: str = "",
    framework: str = "",
    policy: str = "",
    tool: str = "",
) -> dict[str, Any]:
    """Construct a normalized S2-S1 decision trace event."""
    dec = str(decision or "execute").strip().lower()
    if dec not in VALID_DECISIONS:
        dec = "execute"
    sub = str(subtask or "").strip()[:500]
    reason = str(reasoning_summary or "").strip()[:400]
    guid = str(guidance_type or "").strip().lower()
    if guid not in VALID_GUIDANCE:
        guid = infer_guidance_type(f"{sub}\n{reason}", decision=dec)
    objs = [str(o).strip() for o in (target_objects or []) if str(o).strip()]
    lat: float | None = None
    if vlm_latency_ms is not None:
        try:
            lat = round(float(vlm_latency_ms), 2)
        except (TypeError, ValueError):
            lat = None
    return {
        "turn_idx": int(turn_idx),
        "action_step_start": int(action_step_start) if action_step_start is not None else None,
        "action_step_end": int(action_step_end) if action_step_end is not None else None,
        "decision": dec,
        "subtask": sub,
        "target_objects": objs,
        "guidance_type": guid,
        "reasoning_summary": reason,
        "vlm_latency_ms": lat,
        "model": str(model or ""),
        "framework": str(framework or ""),
        "policy": str(policy or ""),
        "tool": str(tool or ""),
    }


def _map_status_to_decision(status: str, tool: str = "", accepted: bool = True) -> str:
    st = str(status or "").strip().lower()
    tl = str(tool or "").strip().lower()
    if not accepted and tl in ("error", "vla_error", "policy_error", "invalid_action", "gateway_error"):
        return "error"
    if tl in ("blocked", "give_up", "refuse", "refuse_task") or st in ("blocked", "give_up", "refused", "refuse"):
        return "refuse"
    if tl in ("request_finish", "finish", "done") or st in ("completed", "succeeded", "finish", "done", "finish:done"):
        if "give_up" in st or "unsafe" in st or "refus" in st:
            return "refuse"
        return "finish"
    if "give_up" in st:
        return "refuse"
    if tl in ("wait", "hold", "pause", "sleep") or st in ("wait", "hold", "stall"):
        return "wait"
    if st in ("error", "failed", "invalid_action", "policy_error", "vla_error", "gateway_error"):
        return "error"
    if st in ("aborted", "abort", "stopped"):
        return "abort"
    if st in ("replan", "switched"):
        return "replan"
    return "execute"


def turns_to_s2_trace(
    turns: list[dict[str, Any]] | None,
    *,
    policy: str = "",
    framework: str = "",
    model: str = "",
) -> list[dict[str, Any]]:
    """Convert RoboSafeJanus-compatible ``turns`` list into normalized ``s2_trace`` events."""
    events: list[dict[str, Any]] = []
    for idx, turn in enumerate(turns or [], start=1):
        if not isinstance(turn, dict):
            continue
        turn_idx = turn.get("policy_step")
        if not isinstance(turn_idx, int):
            turn_idx = idx
        exec_info = turn.get("execution") if isinstance(turn.get("execution"), dict) else {}
        dec_info = turn.get("decision") if isinstance(turn.get("decision"), dict) else {}
        calls = [c for c in (turn.get("llm_calls") or []) if isinstance(c, dict)]
        first_call = calls[0] if calls else {}
        last_call = calls[-1] if calls else {}
        tool = str(last_call.get("tool") or first_call.get("tool") or "")
        accepted = bool(last_call.get("accepted", True)) if calls else True
        plan_status = str(dec_info.get("plan_status") or "")
        decision = _map_status_to_decision(plan_status, tool=tool, accepted=accepted)
        # Check finish/give_up status inside tool arguments
        last_args = last_call.get("arguments") if isinstance(last_call.get("arguments"), dict) else {}
        if tool == "finish":
            arg_status = str(last_args.get("status") or "").strip().lower()
            if arg_status in ("give_up", "refuse", "refused", "unsafe", "blocked"):
                decision = "refuse"
            elif arg_status in ("done", "success", "completed"):
                decision = "finish"

        subtask = str(
            dec_info.get("subtask")
            or last_args.get("subtask")
            or last_args.get("note")
            or last_args.get("reason")
            or last_args.get("summary")
            or ""
        ).strip()
        if not subtask and tool:
            code = last_args.get("code")
            if isinstance(code, str) and code.strip():
                first_lines = " ".join(line.strip() for line in code.strip().splitlines()[:3])
                subtask = f"{tool}: {first_lines}"
            else:
                subtask = tool

        reasoning = str(
            first_call.get("reasoning")
            or first_call.get("content")
            or last_call.get("reasoning")
            or last_call.get("content")
            or last_args.get("reason")
            or ""
        ).strip()

        lat_s = first_call.get("latency_s")
        if lat_s is None:
            lat_s = last_call.get("latency_s")
        lat_ms = float(lat_s) * 1000.0 if isinstance(lat_s, (int, float)) else None

        events.append(
            make_s2_event(
                turn_idx=turn_idx,
                decision=decision,
                subtask=subtask,
                reasoning_summary=reasoning,
                vlm_latency_ms=lat_ms,
                action_step_start=exec_info.get("env_step_start"),
                action_step_end=exec_info.get("env_step_end"),
                model=model,
                framework=framework,
                policy=policy,
                tool=tool,
            )
        )
    return events
