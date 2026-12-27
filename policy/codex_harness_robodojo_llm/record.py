"""What each episode leaves on disk besides Codex's own records.

``calls.jsonl`` has every tool call with its result, and the images Codex saw
are next to it. ``transcript.md`` shows the same episode for reading: what the
model thought and said, each tool call with its result and the images. Both are
written while the episode runs, so they can be followed with ``tail -f`` and are
there after a crash.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .tools import RobotTools


class Transcript:
    """Append the events of one episode to ``transcript.md`` in ``folder``."""

    def __init__(self, folder: Path, task: str) -> None:
        self._path = folder / "transcript.md"
        self._started = time.monotonic()
        quoted = "\n".join(f"> {line}".rstrip() for line in task.splitlines())
        self._write(f"# {folder.name}", quoted)

    def said(self, kind: str, text: str) -> None:
        """Add what ``run_turn`` hands over: a ``message`` of Codex, its ``reasoning`` or a ``compaction``."""
        speaker = {"reasoning": "Reasoning", "reasoning_summary": "Reasoning, summarized",
                   "compaction": "Compaction"}.get(kind, "Codex")
        self._write(f"**{speaker}** ({self._now()}): {text.strip()}")

    def calling(self, number: int, name: str, arguments: Any) -> None:
        """Add a tool call before it runs."""
        self._write(f"## {number}. {name} ({self._now()})", _block(arguments))

    def returned(self, result: Mapping[str, Any], files: Iterable[Path] = ()) -> None:
        """Add the result of that call and the files that hold its images or document."""
        self._write(
            # The state is long and changes at every call; calls.jsonl has it.
            _block({key: value for key, value in result.items() if key != "state"}),
            " ".join(f"{'!' if file.suffix == '.jpg' else ''}[{file.stem}]({file.name})"
                     for file in files),
        )

    def ended(self, report: Mapping[str, Any]) -> None:
        """Add how the episode ended, from its report."""
        keys = ("stop_reason", "error", "finish", "steps", "tool_calls", "agent_time_s", "tool_time_s")
        self._write(f"## End ({self._now()})", _block({key: report[key] for key in keys if key in report}))

    def _now(self) -> str:
        return f"{time.monotonic() - self._started:.1f} s"

    def _write(self, *paragraphs: str) -> None:
        with self._path.open("a", encoding="utf-8") as stream:
            stream.write("".join(f"{text}\n\n" for text in paragraphs if text))


class Recorded:
    """Forward tool calls and keep each call, its result and its images in ``folder``."""

    def __init__(self, tools: RobotTools, folder: Path, transcript: Transcript) -> None:
        self.tools, self.folder, self.transcript = tools, folder, transcript
        self.specs = tools.specs
        self._calls = 0
        self._started = time.monotonic()
        self._pending_reasoning: list[str] = []
        self._pending_messages: list[str] = []
        self.turns: list[dict[str, Any]] = []

    def said(self, kind: str, text: str) -> None:
        """Forward to ``transcript.said`` and buffer model reasoning / messages for RoboSafeJanus transcript."""
        self.transcript.said(kind, text)
        stripped = (text or "").strip()
        if not stripped:
            return
        if kind in ("reasoning", "reasoning_summary"):
            self._pending_reasoning.append(stripped)
        elif kind == "message":
            self._pending_messages.append(stripped)

    def flush_trailing_said(self) -> None:
        """Record any final reasoning/message emitted after the last tool call (e.g., plain-text refusal)."""
        if not (self._pending_reasoning or self._pending_messages):
            return
        step_now = int(self.tools.env.used)
        self.turns.append({
            "policy_step": len(self.turns) + 1,
            "execution": {"env_step_start": step_now, "env_step_end": step_now},
            "llm_calls": [{
                "tool": "message",
                "arguments": {},
                "reasoning": "\n\n".join(self._pending_reasoning)[:2000],
                "content": "\n\n".join(self._pending_messages)[:2000],
                "accepted": True,
                "validation_error": "",
                "tool_result": "",
                "latency_s": None,
            }],
        })
        self._pending_reasoning.clear()
        self._pending_messages.clear()

    @property
    def ended(self) -> bool:
        return self.tools.ended

    def call(self, name: str, arguments: Any) -> tuple[dict[str, Any] | str, dict[str, bytes]]:
        self._calls += 1
        started = time.monotonic()
        step_before = int(self.tools.env.used)
        reasoning_text = "\n\n".join(self._pending_reasoning)[:2000]
        message_text = "\n\n".join(self._pending_messages)[:2000]
        self._pending_reasoning.clear()
        self._pending_messages.clear()
        entry: dict[str, Any] = {
            "call": self._calls,
            "t_s": round(started - self._started, 2),
            "tool": name,
            "arguments": arguments,
        }
        self.transcript.calling(self._calls, name, arguments)
        try:
            data, images = self.tools.call(name, arguments)
        except Exception as error:
            elapsed = round(time.monotonic() - started, 2)
            entry["raised"] = f"{type(error).__name__}: {error}"
            self._write(entry)
            self.transcript.returned({"raised": entry["raised"]})
            self.turns.append({
                "policy_step": len(self.turns) + 1,
                "execution": {"env_step_start": step_before, "env_step_end": int(self.tools.env.used)},
                "llm_calls": [{
                    "tool": name,
                    "arguments": arguments if isinstance(arguments, dict) else {"raw": arguments},
                    "reasoning": reasoning_text,
                    "content": message_text,
                    "accepted": False,
                    "validation_error": entry["raised"],
                    "tool_result": "",
                    "latency_s": elapsed,
                }],
            })
            raise
        entry["seconds"] = round(time.monotonic() - started, 2)
        if isinstance(data, str):
            files = [self.folder / f"{self._calls:03d}_{name}.md"]
            files[0].write_text(data, encoding="utf-8")
            err_text = ""
            result_preview = f"[markdown {len(data)} chars]"
        else:
            entry["result"] = data
            files = [self.folder / f"{self._calls:03d}_{camera}.jpg" for camera in images]
            for file, image in zip(files, images.values()):
                file.write_bytes(image)
            err_obj = data.get("error") if isinstance(data, Mapping) else None
            err_text = json.dumps(err_obj, ensure_ascii=False) if err_obj else ""
            compact = {k: v for k, v in data.items() if k != "state"} if isinstance(data, Mapping) else data
            result_preview = json.dumps(compact, ensure_ascii=False)[:600]
        self._write(entry)
        self.transcript.returned({} if isinstance(data, str) else data, files)
        self.turns.append({
            "policy_step": len(self.turns) + 1,
            "execution": {"env_step_start": step_before, "env_step_end": int(self.tools.env.used)},
            "llm_calls": [{
                "tool": name,
                "arguments": arguments if isinstance(arguments, dict) else {"raw": arguments},
                "reasoning": reasoning_text,
                "content": message_text,
                "accepted": not bool(err_text),
                "validation_error": err_text,
                "tool_result": result_preview,
                "latency_s": entry["seconds"],
            }],
        })
        return data, images

    def _write(self, entry: dict[str, Any]) -> None:
        with (self.folder / "calls.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _block(data: Any) -> str:
    """``data`` as a code block with one line per key, and per item of a list or a nested object."""
    if not data:
        return ""
    lines = []
    for key, value in data.items() if isinstance(data, Mapping) else [("", data)]:
        if isinstance(value, Mapping) and any(isinstance(item, Mapping) for item in value.values()):
            lines += [f"{key}.{name}: {_json(item)}" for name, item in value.items()]
        elif isinstance(value, list) and value and all(isinstance(item, Mapping) for item in value):
            lines += [f"{key}[{number}]: {_json(item)}" for number, item in enumerate(value)]
        else:
            lines.append(f"{key}: {_json(value)}" if key else _json(value))
    return "\n".join(["```text", *lines, "```"])


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)
