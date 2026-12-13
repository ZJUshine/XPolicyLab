# Hierarchical_Agent

Open-vocabulary, closed-loop hierarchical agent for XPolicyLab (Route A: client/deploy orchestration over any unmodified low-level VLA policy server such as `Pi_05`, `Pi_0`, `GR00T_N17`, or `LingBot_VLA`).

Architecture inspired by FluxVLA's `HierarchicalPolicy` + `AgentHarnessPolicy`:
- **`XPolicyLab/hierarchical/planner.py`**: `OpenAIResponsesPlanner` (`POST {base_url}/responses`, strict JSON schema, multi-view RGB `CURRENT` + optional `INITIAL` reference frames).
- **`XPolicyLab/hierarchical/harness.py`**: `AgentHarness` with minimum execution hold (`min_subtask_chunks`), multi-chunk switch confirmation (`switch_confirmations`), immediate zero-debounce `blocked` handling, and visual stall detection (`VisualChangeObserver`).
- **`XPolicyLab/hierarchical/memory.py`**: bounded `EpisodeMemory` distinguishing issued vs acknowledged execution steps, plus optional append-only `events.jsonl` / `memory.json` / keyframe PNG traces.
- **`XPolicyLab/hierarchical/controller.py` & `runtime.py`**: stateful open-vocabulary controller and client-side orchestration loops that inject active subtasks into `obs["instruction"]` and reset low-level VLA caches on subtask switches.

## Quick Start

```bash
export OPENAI_API_KEY=...
export OPENAI_BASE_URL=https://api.openai.com/v1
export XPL_HIERARCHICAL_MODEL=gpt-6.3-astra
export XPL_HIERARCHICAL_COMPLETION_MODE=agent       # disabled | agent
export XPL_HIERARCHICAL_ALLOW_REQUEST_FINISH=false  # true to allow request_finish
export XPL_HIERARCHICAL_BASE_POLICY=Pi_05

bash XPolicyLab/policy/Hierarchical_Agent/eval.sh \
  RoboDojo <task> <ckpt_name> arx_x5 joint 0 0 1 uv RoboDojo
```
