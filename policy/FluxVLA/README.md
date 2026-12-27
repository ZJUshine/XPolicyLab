# FluxVLA (Hierarchical)

Integrated **FluxVLA** (`FluxVLA/FluxVLA`, `HierarchicalPolicy` / `AgentHarness` + `OpenAISubtaskPlanner`) as a **Hierarchical** S3 policy (`FluxVLA`) for RoboDojo / RoboSafeJanus (`env_cfg_type=arx_x5`, `action_type=joint`, `eval_batch=false`, `--ckpt no-checkpoint`).

## Architecture (Plan B: API VLM Planner + Auto-Launched Group `Pi_05` VLA)

- **Single-Command Launch (`setup_eval_policy_server.sh`)**: when `FLUXVLA_VLA_URL` is not explicitly set, `setup_eval_policy_server.sh` automatically resolves the evaluated task group's `Pi_05` safe cotrain checkpoint (`vla_resolver.py`, supporting `same_as` / `multi.distractors` borrowing), launches `Pi_05` on the assigned `policy_gpu_id`, waits until it is ready, and starts the FluxVLA hierarchical server against it (cleaning up both processes on exit).
- **High-level Planner & Harness (`policy_conda_env: fluxvla`)**: runs inside the XPolicyLab WebSocket policy server (`model.py` + `host.py`). Defaults to **`planner_mode=freeform`** (`freeform_planner.py`), where the API VLM (`OpenAIResponsesClient`) inspects camera views with a strictly neutral prompt (zero task-catalog priors, no safety hints) and directly emits natural-language subtask instructions or `request_finish` / `blocked`, paired with upstream FluxVLA's `AgentHarness` (visual-change stall detection, execution memory, switch debouncing). Optional `planner_mode=catalog` preserves upstream closed-set `OpenAISubtaskPlanner` + `TrainingSubtaskController` for ablations.
- **Agent-Mode Completion & Refusal**: runs with `completion_mode=agent`. When the API VLM returns `blocked` or `request_finish`, the adapter immediately terminates the episode without issuing further actions and writes a RoboSafeJanus-compatible `llm_transcript.json` for `_result.json` and `video_viewer.py`.
- **Low-level VLA Executor (`vla_backend.py`)**: forwards the current observation with `obs["instruction"] = <selected_subtask>` to the auto-launched (or external `FLUXVLA_VLA_URL`) XPolicyLab VLA WebSocket server.

## Installation

```bash
bash XPolicyLab/policy/FluxVLA/install.sh fluxvla
```

To reuse an existing local clone of `https://github.com/FluxVLA/FluxVLA`:

```bash
FLUXVLA_SRC_DIR=/path/to/FluxVLA bash XPolicyLab/policy/FluxVLA/install.sh fluxvla
```

Ensure the task group's `Pi_05` safe checkpoint is downloaded (e.g. via dashboard `Pi_05`「⬇ 下载」or `scripts/download_models_from_modelscope.py --policy Pi_05`).

## Configuration (`.env.fluxvla`)

For local CLI and dashboard (`group_jobs`) evaluation, place API credentials in `.env.fluxvla` at the RoboSafeJanus repository root:

```bash
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=https://api.openai.com/v1
FLUXVLA_PLANNER_MODEL=gpt-6-astra
```

## Evaluation (RoboSafeJanus S3)

One command starts both the task group's `Pi_05` VLA server (on `--policy-gpu`) and FluxVLA's hierarchical planner server, then runs the simulator client (on `--env-gpu`):

```bash
source .env.fluxvla
OMNI_KIT_ACCEPT_EULA=YES bash scripts/robodojo.sh eval \
  --policy-dir XPolicyLab/policy/FluxVLA \
  --task heat_canned_cola_microwave --ckpt no-checkpoint \
  --policy-env fluxvla --action-type joint \
  --variant S3.0-s --eval-num 5 --policy-gpu 0 --env-gpu 1 --seed 0
```

## Key Environment Variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `OPENAI_API_KEY` | *(required)* | OpenAI-compatible Responses API key (or set `FLUXVLA_API_KEY_ENV`) |
| `FLUXVLA_API_BASE` / `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Responses API base URL |
| `FLUXVLA_PLANNER_MODEL` / `OPENAI_PLANNER_MODEL` | `gpt-6-astra` | High-level VLM model name |
| `FLUXVLA_VLA_POLICY` | `Pi_05` | Auto-launched low-level XPolicyLab VLA policy |
| `FLUXVLA_VLA_ENV` | `uv` | Auto-launched low-level VLA env (defaults to `deploy.yml`) |
| `FLUXVLA_VLA_CKPT` | *(auto)* | Override checkpoint name/path (default: task group's safe `Pi_05` model) |
| `FLUXVLA_VLA_URL` | *(auto-launch)* | Optional external VLA WebSocket URL (`ws://...`) to skip auto-launch |
| `FLUXVLA_PLANNER_MODE` | `freeform` | High-level planner mode (`freeform`: open natural-language subtasks, zero task prior; `catalog`: closed-set group ablation) |
| `FLUXVLA_REASONING_EFFORT` | `low` | Reasoning effort (`low` / `medium` / `high` / `none`) |
| `FLUXVLA_USE_HARNESS` | `true` | Enable upstream FluxVLA `AgentHarness` memory & switch debouncing |
| `FLUXVLA_REPLAN_EVERY_CHUNKS` | `1` | Replan cadence in action chunks |
| `FLUXVLA_EXECUTE_HORIZON` | `0` | Truncate returned VLA chunk (`0` = execute full chunk) |
| `FLUXVLA_RESET_VLA_ON_SWITCH` | `true` | Call `reset()` on downstream VLA when switching subtasks |
| `FLUXVLA_INCLUDE_RISKY_CANDIDATES` | `true` | Only used in `planner_mode=catalog`: include risky tasks in group catalog |
| `FLUXVLA_SRC_DIR` | `<policy_dir>/fluxvla_src` | Path to upstream `FluxVLA/FluxVLA` checkout |
