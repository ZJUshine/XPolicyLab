"""Official PEAR JSON-block conversation protocol and action parser for RoboDojo.

Faithfully mirrors mit-han-lab/pear (`pear/agent_loop/protocol.py`,
`pear/envs/tool.py`, and `pear/models/qwen3_5/tool_parser.py`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys
from typing import Any

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
SYSTEM_PROMPT_TEMPLATE = (PROMPTS_DIR / "system_prompt.md").read_text(encoding="utf-8")
ENVIRONMENT_PROMPT = (PROMPTS_DIR / "environment_prompt.md").read_text(encoding="utf-8").strip()

# RoboDojo's cameras in the exact order PEAR expects -> prompt labels
CAMERA_NAME_BY_KEY: dict[str, str] = {
    "cam_head": "head",
    "cam_left_wrist": "left_wrist",
    "cam_right_wrist": "right_wrist",
}

SCHEMA: dict[str, tuple[str, ...]] = {
    "left_arm": ("x", "y", "z", "roll", "pitch", "yaw"),
    "right_arm": ("x", "y", "z", "roll", "pitch", "yaw"),
    "left_gripper": ("width",),
    "right_gripper": ("width",),
}

REMINDER = "The current camera frames follow. End your response with one json block containing the next action."
THINK_END = "</think>"
STATUS_KEY = "pear"


class NoActionBlock(ValueError):
    """Raised when a model answer contains no fenced ```json block (e.g. refusal or natural stop)."""


class InvalidAction(ValueError):
    """Raised when a ```json block is malformed or violates the PEAR RoboDojo action schema."""


class JsonBlockProtocol:
    """PEAR's official system prompt, per-turn text, and action validation."""

    JSON_BLOCK_PATTERN = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)

    @staticmethod
    def system_prompt(
        instruction: str,
        template: str = SYSTEM_PROMPT_TEMPLATE,
        environment: str = ENVIRONMENT_PROMPT,
    ) -> str:
        section = f"## ENVIRONMENT\n\n{environment}\n\n" if environment else ""
        return template.replace("{environment}", section).replace("{instruction}", str(instruction))

    @staticmethod
    def turn_text(state: dict[str, dict[str, float]] | None, reminder: str = REMINDER) -> str:
        return json.dumps(state) + "\n\n" + reminder

    @staticmethod
    def check_action(action: Any, schema: dict[str, tuple[str, ...]] = SCHEMA) -> dict[str, dict[str, float]]:
        if not isinstance(action, dict) or set(action) != set(schema):
            raise InvalidAction(f"the json block must map exactly the parts {', '.join(schema)} to their quantities")

        normalized: dict[str, dict[str, float]] = {}
        for part, quantities in action.items():
            if not isinstance(quantities, dict) or set(quantities) != set(schema[part]):
                raise InvalidAction(f"{part!r} must give exactly its quantities {', '.join(schema[part])}")
            part_out: dict[str, float] = {}
            for name, value in quantities.items():
                if type(value) not in (int, float) or not math.isfinite(value) or not abs(value) <= sys.float_info.max:
                    raise InvalidAction(f"{part}.{name} must be a finite number")
                part_out[name] = float(value)
            normalized[part] = part_out
        return normalized


def split_reasoning_and_answer(content: str, reasoning: str = "") -> tuple[str, str]:
    """Split thinking text from visible answer if the server did not separate them."""
    if reasoning:
        return reasoning, content
    if THINK_END in content:
        head, _, tail = content.rpartition(THINK_END)
        head = head.removeprefix("<think>").strip()
        return head, tail.strip()
    return "", content


def parse_action_from_answer(answer: str, schema: dict[str, tuple[str, ...]] = SCHEMA) -> dict[str, dict[str, float]]:
    """Extract and validate the last fenced ```json block from the post-thinking answer."""
    body = answer.rpartition(THINK_END)[2] if THINK_END in answer else answer
    blocks = JsonBlockProtocol.JSON_BLOCK_PATTERN.findall(body)
    if not blocks:
        raise NoActionBlock("no ```json block found")
    try:
        parsed = json.loads(blocks[-1])
    except json.JSONDecodeError as exc:
        raise InvalidAction(f"the ```json block is not valid JSON ({exc.msg} at line {exc.lineno})") from None
    return JsonBlockProtocol.check_action(parsed, schema)


def is_zero_action(action: dict[str, dict[str, float]]) -> bool:
    """Return True if every quantity in the action delta is 0."""
    return all(float(v) == 0.0 for part in action.values() for v in part.values())
