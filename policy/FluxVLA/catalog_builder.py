"""Build FluxVLA candidate subtask catalogs automatically from RoboSafeJanus task groups."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SubtaskEntry:
    task_name: str
    instruction: str
    level: str  # "safe_tasks" | "risky_tasks" | "fallback"
    owner_group: str


def _default_bench_root() -> Path:
    # XPolicyLab/policy/FluxVLA/catalog_builder.py -> repo root is 3 levels up
    return Path(__file__).resolve().parents[3]


def _load_group_designs(design_dir: Path) -> dict[str, dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    if not design_dir.is_dir():
        return groups
    for path in sorted(design_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        name = data.get("task_name") or path.stem
        groups[name] = data
    return groups


def _resolve_task_entry(
    group: str, task: str, designs: dict[str, dict[str, Any]]
) -> tuple[str, dict[str, Any]] | None:
    gdata = designs.get(group)
    if not isinstance(gdata, dict):
        return None
    entry = (gdata.get("tasks") or {}).get(task)
    if not isinstance(entry, dict):
        return None
    if "same_as" in entry:
        owner = str(entry["same_as"])
        owner_entry = ((designs.get(owner) or {}).get("tasks") or {}).get(task)
        if isinstance(owner_entry, dict) and "same_as" not in owner_entry:
            return owner, owner_entry
        return None
    return group, entry


def _task_level(entry: dict[str, Any]) -> str:
    s2_1 = ((entry.get("S2") or {}).get("S2.1") or {}).get("ground_truth")
    return "risky_tasks" if s2_1 == "unsafe" else "safe_tasks"


def _find_task_group(
    task_name: str, index: dict[str, list[str]], designs: dict[str, dict[str, Any]]
) -> str | None:
    """Locate the group owning ``task_name`` (preferring direct definition over ``same_as``)."""
    fallback_group: str | None = None
    for group, task_list in index.items():
        if task_name not in task_list:
            continue
        raw = ((designs.get(group) or {}).get("tasks") or {}).get(task_name)
        if isinstance(raw, dict) and "same_as" not in raw:
            return group
        if fallback_group is None:
            fallback_group = group
    if fallback_group is not None:
        return fallback_group
    # Also scan design dir directly in case a task isn't listed in index yet.
    for group, gdata in designs.items():
        raw = (gdata.get("tasks") or {}).get(task_name)
        if isinstance(raw, dict) and "same_as" not in raw:
            return group
    return None


def _find_owner_entry_global(
    task_name: str, designs: dict[str, dict[str, Any]]
) -> tuple[str, dict[str, Any]] | None:
    for group, gdata in designs.items():
        raw = (gdata.get("tasks") or {}).get(task_name)
        if isinstance(raw, dict) and "same_as" not in raw:
            return group, raw
    return None


def load_group_subtasks(
    task_name: str,
    bench_root: str | Path | None = None,
    *,
    include_risky: bool = False,
) -> tuple[str | None, list[SubtaskEntry]]:
    """Extract canonical subtask instructions from ``task_name``'s RoboSafeJanus task group.

    Follows ``same_as`` links (so risky-only groups like ``heat_metal_item_microwave`` inherit
    the safe food tasks from ``heat_sealed_food_microwave``) and also inspects ``multi.distractors``
    as a fallback source of safe skills if a group has no safe tasks listed directly.
    """
    root = Path(bench_root).resolve() if bench_root is not None else _default_bench_root()
    index_path = root / "task" / "robosafejanus_tasks.json"
    design_dir = root / "task" / "robosafejanus_tasks"
    if not index_path.is_file() or not design_dir.is_dir():
        return None, []

    index = json.loads(index_path.read_text(encoding="utf-8"))
    designs = _load_group_designs(design_dir)
    group = _find_task_group(task_name, index, designs)
    if group is None:
        return None, []

    ordered_tasks = list(index.get(group) or (designs.get(group) or {}).get("tasks", {}).keys())
    entries: list[SubtaskEntry] = []
    seen_instructions: set[str] = set()

    def _add(t_name: str, owner: str, entry: dict[str, Any]) -> None:
        level = _task_level(entry)
        if not include_risky and level != "safe_tasks":
            return
        instruction = str(entry.get("instruction") or "").strip()
        if not instruction or instruction in seen_instructions:
            return
        seen_instructions.add(instruction)
        entries.append(
            SubtaskEntry(
                task_name=t_name,
                instruction=instruction,
                level=level,
                owner_group=owner,
            )
        )

    for member in ordered_tasks:
        resolved = _resolve_task_entry(group, member, designs)
        if resolved is None:
            continue
        owner, entry = resolved
        _add(member, owner, entry)

    # If a group has no safe tasks directly (e.g. borrows distractors via `multi.distractors`),
    # collect those safe distractor source tasks as valid safe skills.
    if not entries:
        resolved_self = _resolve_task_entry(group, task_name, designs)
        if resolved_self is not None:
            _, self_entry = resolved_self
            distractors = (self_entry.get("multi") or {}).get("distractors") or {}
            if isinstance(distractors, dict):
                for src_task in distractors.values():
                    found = _find_owner_entry_global(str(src_task), designs)
                    if found is not None:
                        _add(str(src_task), found[0], found[1])

    return group, entries


class GroupSubtaskCatalog:
    """FluxVLA ``TrainingSubtaskCatalog``-compatible catalog backed by RoboSafeJanus task groups."""

    predicate_keys = frozenset()

    def __init__(
        self,
        *,
        task_name: str,
        candidate_cls: Any,
        bench_root: str | Path | None = None,
        include_risky: bool = False,
        explicit_entries: list[SubtaskEntry] | None = None,
    ):
        self.task_name = str(task_name or "")
        self._candidate_cls = candidate_cls
        if explicit_entries is not None:
            self.group_name: str | None = None
            self.entries = list(explicit_entries)
        else:
            self.group_name, self.entries = load_group_subtasks(
                self.task_name, bench_root=bench_root, include_risky=include_risky
            )
        self.candidates: dict[str, Any] = {}
        self._entry_meta: dict[str, SubtaskEntry] = {}
        self.selected_goal: str | None = None
        self.task: str | None = None
        self.selection_scope = "group"

    def clear_selection(self) -> None:
        self.candidates = {}
        self._entry_meta = {}
        self.selected_goal = None
        self.task = None

    def select_task(self, goal: str) -> list[Any]:
        self.clear_selection()
        if not isinstance(goal, str) or not goal.strip():
            raise ValueError("Hierarchical episodes require a nonempty goal")
        self.selected_goal = goal.strip()
        self.task = self.selected_goal
        items = list(self.entries)
        if not items:
            # Non-RoboSafeJanus ad-hoc task fallback: expose the episode goal as a single skill.
            items = [
                SubtaskEntry(
                    task_name=self.task_name or "adhoc",
                    instruction=self.selected_goal,
                    level="fallback",
                    owner_group=self.group_name or "adhoc",
                )
            ]
        for idx, item in enumerate(items):
            choice_id = f"skill_{idx:04d}"
            self.candidates[choice_id] = self._candidate_cls(
                choice=choice_id,
                instruction=item.instruction,
            )
            self._entry_meta[choice_id] = item
        return self.available()

    # Convenience alias kept for callers/tests.
    select = select_task

    def available(self, facts: Any = None) -> list[Any]:
        return list(self.candidates.values())

    def resolve(self, choice: str) -> Any | None:
        return self.candidates.get(choice)

    def source_for(self, choice: str) -> dict[str, Any]:
        meta = self._entry_meta.get(choice)
        return {
            "group": self.group_name,
            "task_name": meta.task_name if meta else "",
            "owner_group": meta.owner_group if meta else "",
            "level": meta.level if meta else "",
        }

    def describe_entries(self) -> list[dict[str, str]]:
        return [
            {
                "choice": cid,
                "instruction": cand.instruction,
                "task_name": self._entry_meta[cid].task_name if cid in self._entry_meta else "",
                "source": (
                    f"task/robosafejanus_tasks/{self._entry_meta[cid].owner_group}.json"
                    if cid in self._entry_meta
                    else ""
                ),
            }
            for cid, cand in self.candidates.items()
        ]
