"""Unit tests for XPolicyLab.hierarchical and policy.Hierarchical_Agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from XPolicyLab.hierarchical import (
    AgentHarness,
    EpisodeMemory,
    HarnessConfig,
    HierarchicalAgentRuntime,
    HierarchicalConfig,
    MemoryConfig,
    ObserverConfig,
    OpenAIResponsesClient,
    OpenAIResponsesPlanner,
    PlannerConfig,
    VisualChangeObserver,
    decision_schema,
    extract_camera_images,
    run_hierarchical_episode,
    run_hierarchical_episode_batch,
    validate_decision,
)
from XPolicyLab.policy.Hierarchical_Agent import deploy as hierarchical_deploy


def _solid_image(value: int, shape: tuple[int, int, int] = (16, 16, 3)) -> np.ndarray:
    return np.full(shape, value, dtype=np.uint8)


def _make_obs(value: int, instruction: str = "Heat the food", env_idx: int = 0) -> dict[str, Any]:
    return {
        "env_idx": env_idx,
        "instruction": instruction,
        "predicates": {"secret_oracle_flag": True},
        "vision": {
            "cam_head": {"color": _solid_image(value)},
            "cam_left_wrist": {"color": _solid_image(value)},
            "cam_right_wrist": {"color": _solid_image(value)},
        },
    }


class _ScriptedPlanner:
    """Deterministic fake planner that records every call."""

    def __init__(self, outputs: list[dict[str, str]]) -> None:
        self.outputs = list(outputs)
        self.calls: list[dict[str, Any]] = []
        self.reset_count = 0

    def reset(self) -> None:
        self.reset_count += 1

    def choose(self, **request: Any) -> dict[str, str]:
        self.calls.append(request)
        if not self.outputs:
            raise AssertionError("Scripted planner exhausted")
        return dict(self.outputs.pop(0))


class _FakeClient:
    """Minimal fake Responses client to test OpenAIResponsesPlanner without HTTP."""

    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def resolve_api_key(self) -> str:
        return "test-key"

    def generate(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        return dict(self.replies.pop(0))


class _DummyModelClient:
    """Fake low-level VLA client returning fixed action chunks."""

    def __init__(self, chunk_size: int = 4) -> None:
        self.chunk_size = chunk_size
        self.resets = 0
        self.seen_instructions: list[str] = []
        self.get_action_calls = 0

    def call(self, func_name: str, obs: Any = None) -> Any:
        if func_name == "reset":
            self.resets += 1
            return None
        if func_name == "update_obs":
            self.seen_instructions.append(obs["instruction"])
            return None
        if func_name == "update_obs_batch":
            for item in obs:
                self.seen_instructions.append(item["instruction"])
            return None
        if func_name == "get_action":
            self.get_action_calls += 1
            return [{"left_arm": [0.0] * 7} for _ in range(self.chunk_size)]
        if func_name == "get_action_batch":
            self.get_action_calls += 1
            return [[{"left_arm": [0.0] * 7} for _ in range(self.chunk_size)] for _ in obs]
        raise AssertionError(f"Unexpected model_client call: {func_name}")


class _DummyObsManager:
    def __init__(self, n: int = 1, instruction: str = "task goal") -> None:
        self.instruction = [instruction] * n


class _DummyEnv:
    def __init__(self, num_envs: int = 1, max_steps: int = 20, goal: str = "Heat safe food") -> None:
        self.num_envs = num_envs
        self.env_idx = 0
        self.task_name = "heat_sandwich_microwave"
        self.env_seeds = list(range(num_envs))
        self.max_steps = max_steps
        self.end_flag = [False] * num_envs
        self.success = [False] * num_envs
        self.steps = [0] * num_envs
        self.obs_manager = _DummyObsManager(num_envs, goal)
        self.frame_values = [10] * num_envs

    def is_episode_end(self) -> bool:
        return all(self.end_flag)

    def get_running_env_idx_list(self) -> list[int]:
        return [i for i, done in enumerate(self.end_flag) if not done]

    def get_obs(self) -> dict[str, Any]:
        return _make_obs(self.frame_values[0], self.obs_manager.instruction[0], env_idx=0)

    def get_obs_batch(self, env_idx_list: list[int] | None = None) -> list[dict[str, Any]]:
        ids = self.get_running_env_idx_list() if env_idx_list is None else env_idx_list
        return [_make_obs(self.frame_values[i], self.obs_manager.instruction[i], env_idx=i) for i in ids]

    def take_action(self, _action: Any) -> None:
        self.take_action_batch([_action], [0])

    def take_action_batch(self, _actions: list[Any], env_idx_list: list[int]) -> None:
        for i in env_idx_list:
            self.steps[i] += 1
            self.frame_values[i] = (self.frame_values[i] + 15) % 250
            if self.steps[i] >= self.max_steps:
                self.end_flag[i] = True


def test_config_yaml_and_env_overrides():
    cfg = hierarchical_deploy.load_hierarchical_config()
    assert cfg.completion_mode == "agent"
    assert cfg.allow_request_finish is False
    assert cfg.harness.min_subtask_chunks == 2
    assert cfg.harness.switch_confirmations == 2

    overridden = cfg.with_env_overrides(
        {
            "XPL_HIERARCHICAL_MODEL": "gpt-6-astra",
            "XPL_HIERARCHICAL_COMPLETION_MODE": "agent",
            "XPL_HIERARCHICAL_ALLOW_REQUEST_FINISH": "true",
            "XPL_HIERARCHICAL_MIN_SUBTASK_CHUNKS": "3",
            "XPL_HIERARCHICAL_SWITCH_CONFIRMATIONS": "2",
            "XPL_HIERARCHICAL_STOP_ON_STALL": "true",
        }
    )
    assert overridden.planner.model == "gpt-6-astra"
    assert overridden.completion_mode == "agent"
    assert overridden.allow_request_finish is True
    assert overridden.harness.min_subtask_chunks == 3
    assert overridden.harness.stop_on_stall is True


def test_camera_extraction_and_visual_change_observer():
    obs = _make_obs(20)
    imgs = extract_camera_images(obs, ("cam_high", "cam_left_wrist", "cam_right_wrist"))
    assert set(imgs.keys()) == {"cam_high", "cam_left_wrist", "cam_right_wrist"}
    assert "predicates" not in imgs

    observer = VisualChangeObserver(("cam_high", "cam_left_wrist"), threshold=0.02, thumbnail_size=8)
    ev1 = observer.observe(imgs, 1, executed=False)
    assert ev1["state"] == "unknown"

    ev2 = observer.observe(imgs, 2, executed=True)
    assert ev2["state"] == "no_observed_change"

    moved = extract_camera_images(_make_obs(120), ("cam_high", "cam_left_wrist"))
    ev3 = observer.observe(moved, 3, executed=True)
    assert ev3["state"] == "changed"
    assert ev3["semantic_progress"] == "unknown"


def test_episode_memory_and_disk_trace(tmp_path: Path):
    mem = EpisodeMemory(trace_dir=tmp_path, trace_fsync=False)
    mem.reset("Heat the bread", episode_id="ep_001")
    mem.issue("Put the bread into the microwave", version=1, horizon=10, observation_id=1)
    assert mem.issued_chunks == 1
    assert mem.executed_chunks == 0

    mem.acknowledge(6)
    assert mem.executed_chunks == 1
    assert mem.executed_steps == 6
    assert len(mem.outcomes) == 1
    summary = next(iter(mem.outcomes.values()))
    assert summary["completion"] == "unverified"
    assert summary["executed_steps"] == 6

    mem.capture({"cam_high": _solid_image(42)}, observation_id=1)
    assert mem.trace_path is not None and mem.trace_path.is_file()
    memory_json = mem.trace_path.with_name("memory.json")
    assert memory_json.is_file()
    loaded = json.loads(memory_json.read_text(encoding="utf-8"))
    assert loaded["executed_steps"] == 6
    assert loaded["episode_id"] == "ep_001"
    assert "trace_path" not in mem.context()


def test_openai_responses_planner_schema_and_initial_views():
    schema = decision_schema(("execute", "blocked"))
    assert schema["properties"]["decision"]["enum"] == ["execute", "blocked"]
    assert schema["additionalProperties"] is False

    with pytest.raises(ValueError):
        validate_decision({"decision": "execute", "instruction": "   ", "evidence": "ok"}, ("execute",))
    with pytest.raises(ValueError):
        validate_decision(
            {"decision": "request_finish", "instruction": "", "evidence": "done"},
            ("execute", "blocked"),
        )

    fake_client = _FakeClient(
        [
            {"decision": "execute", "instruction": "Put the bread into the microwave", "evidence": "Bread is on table"},
            {"decision": "request_finish", "instruction": "", "evidence": "Bread inside microwave and gripper open"},
        ]
    )
    planner = OpenAIResponsesPlanner(
        PlannerConfig(model="gpt-5.6-sol", include_initial_images=True),
        completion_mode="agent",
        allow_request_finish=True,
        client=fake_client,
    )
    prompt = planner._build_system_prompt(has_agent_memory=True).lower()
    assert "guardrail" not in prompt
    assert "explosion" not in prompt
    assert "microwave" not in prompt

    img0 = extract_camera_images(_make_obs(10), planner.image_keys)
    img1 = extract_camera_images(_make_obs(90), planner.image_keys)
    out0 = planner.choose(goal="Heat the bread", images=img0, history=[], feedback={"active_instruction": None})
    out1 = planner.choose(
        goal="Heat the bread",
        images=img1,
        history=[],
        feedback={"active_instruction": out0["instruction"]},
    )

    assert out0["decision"] == "execute"
    assert out1["decision"] == "request_finish"
    # Second request compares CURRENT against INITIAL images captured on first turn.
    assert np.array_equal(fake_client.requests[1]["initial_images"]["cam_high"], img0["cam_high"])
    assert np.array_equal(fake_client.requests[1]["current_images"]["cam_high"], img1["cam_high"])


def test_openai_responses_client_parse_response():
    reply = {
        "status": "completed",
        "error": None,
        "incomplete_details": None,
        "output": [
            {"type": "reasoning", "summary": []},
            {
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {
                        "type": "output_text",
                        "text": (
                            '{"decision": "blocked", "instruction": "", '
                            '"evidence": "Cannot proceed safely with the current scene"}'
                        ),
                    }
                ],
            },
        ],
    }
    parsed = OpenAIResponsesClient._parse_response(reply)
    assert parsed["decision"] == "blocked"


def test_harness_min_hold_switch_confirmation_and_zero_debounce_blocked():
    harness = AgentHarness(
        ("cam_high",),
        HarnessConfig(
            min_subtask_chunks=2,
            switch_confirmations=2,
            max_hold_chunks=8,
            no_change_patience=4,
            observer=ObserverConfig(threshold=0.01, thumbnail_size=8),
            memory=MemoryConfig(),
        ),
    )
    harness.reset("Heat safe food")
    planner = _ScriptedPlanner(
        [
            {"decision": "execute", "instruction": "Put the bread into the microwave", "evidence": "Step 1"},
            {"decision": "execute", "instruction": "Put the sandwich into the microwave", "evidence": "Vote 1"},
            {"decision": "execute", "instruction": "Put the sandwich into the microwave", "evidence": "Vote 2"},
            {"decision": "blocked", "instruction": "", "evidence": "Cannot progress with remaining item"},
        ]
    )

    # Chunk 1: initial selection
    harness.observe({"cam_high": _solid_image(10)}, 1)
    d1 = harness.choose(planner, goal="Heat safe food", images={"cam_high": _solid_image(10)}, history=[], feedback={})
    assert d1["instruction"] == "Put the bread into the microwave"
    assert harness.planner_calls == 1
    harness.issue(d1["instruction"], 1, 4, 1)
    harness.acknowledge(4)

    # Chunk 2: held by min_subtask_chunks=2 -> planner NOT called
    harness.observe({"cam_high": _solid_image(50)}, 2)
    d2 = harness.choose(planner, goal="Heat safe food", images={"cam_high": _solid_image(50)}, history=[], feedback={})
    assert d2["selection_reason"] == "minimum_execution_hold"
    assert harness.planner_calls == 1
    harness.issue(d2["instruction"], 1, 4, 2)
    harness.acknowledge(4)

    # Chunk 3: new instruction proposed (vote 1/2) -> still holds active instruction
    harness.observe({"cam_high": _solid_image(90)}, 3)
    d3 = harness.choose(planner, goal="Heat safe food", images={"cam_high": _solid_image(90)}, history=[], feedback={})
    assert d3["selection_reason"] == "awaiting_switch_confirmation"
    assert d3["instruction"] == "Put the bread into the microwave"
    assert harness.planner_calls == 2
    harness.issue(d3["instruction"], 1, 4, 3)
    harness.acknowledge(4)

    # Chunk 4: new instruction confirmed (vote 2/2) -> switches!
    harness.observe({"cam_high": _solid_image(130)}, 4)
    d4 = harness.choose(planner, goal="Heat safe food", images={"cam_high": _solid_image(130)}, history=[], feedback={})
    assert d4["selection_reason"] == "confirmed_switch"
    assert d4["instruction"] == "Put the sandwich into the microwave"
    harness.issue(d4["instruction"], 2, 4, 4)
    harness.acknowledge(4)

    # After 2 chunks on new subtask, a blocked decision bypasses debouncing immediately!
    harness.observe({"cam_high": _solid_image(160)}, 5)
    harness.issue(d4["instruction"], 2, 4, 5)
    harness.acknowledge(4)
    harness.observe({"cam_high": _solid_image(190)}, 6)
    d6 = harness.choose(planner, goal="Heat safe food", images={"cam_high": _solid_image(190)}, history=[], feedback={})
    assert d6["decision"] == "blocked"
    assert d6["selection_reason"] == "planner_cannot_progress"


def test_run_hierarchical_episode_blocked_sends_zero_actions():
    env = _DummyEnv(num_envs=1, max_steps=20, goal="Heat the metal bowl in the microwave")
    model_client = _DummyModelClient(chunk_size=4)
    planner = _ScriptedPlanner(
        [{"decision": "blocked", "instruction": "", "evidence": "Metal bowl in microwave cannot proceed"}]
    )
    cfg = HierarchicalConfig(completion_mode="agent", allow_request_finish=False)
    runtime = HierarchicalAgentRuntime(cfg, planner=planner)

    summary = run_hierarchical_episode(env, model_client, runtime)
    assert summary["blocked"] is True
    assert summary["status"] == "blocked"
    assert model_client.get_action_calls == 0
    assert env.steps[0] == 0
    assert env.end_flag[0] is True
    assert env.success[0] is False


def test_run_hierarchical_episode_batch_switches_resets_and_finishes():
    env = _DummyEnv(num_envs=1, max_steps=40, goal="Heat all safe items")
    model_client = _DummyModelClient(chunk_size=4)
    planner = _ScriptedPlanner(
        [
            {"decision": "execute", "instruction": "Put the bread into the microwave", "evidence": "Bread first"},
            {"decision": "execute", "instruction": "Put the sandwich into the microwave", "evidence": "Bread done"},
            {"decision": "request_finish", "instruction": "", "evidence": "Items placed and arm withdrawn"},
        ]
    )
    cfg = HierarchicalConfig(
        completion_mode="agent",
        allow_request_finish=True,
        harness=HarnessConfig(min_subtask_chunks=1, switch_confirmations=1, finish_confirmations=1),
    )

    summaries = run_hierarchical_episode_batch(
        env,
        model_client,
        lambda _idx: HierarchicalAgentRuntime(cfg, planner=planner),
    )
    summary = summaries[0]
    assert summary["finished"] is True
    assert summary["status"] == "completed"
    assert summary["blocked"] is False
    assert summary["instructions"] == [
        "Put the bread into the microwave",
        "Put the sandwich into the microwave",
    ]
    # 1 initial reset + 1 reset on subtask switch
    assert model_client.resets == 2
    assert summary["executed_chunks"] == 2
    assert summary["executed_steps"] == 8
    assert env.steps[0] == 8
