# PEAR

Integrated **PEAR** (`mit-han-lab/pear`, *Post-training Engine for Agentic Robotics*, arXiv:2611.18562) as a Direct EEF XPolicyLab policy (`PEAR`) for RoboDojo / RoboSafeJanus (`env_cfg_type=arx_x5`, `action_type=joint`, `eval_batch=false`).

## Architecture

- **Sim Client (`deploy.py` + `controller.py`)**: runs inside RoboDojo's `RoboDojo` conda env, porting PEAR's official `MotionController` (ARX X5 robot frame, 32-seed CuRobo IK, elbow configuration filtering, 2 cm / 10 deg waypoint interpolation, stall and gripper stop detection).
- **Policy Server (`model.py` + `agent.py` + `protocol.py` + `vllm_client.py`)**: lightweight Python 3.11 WebSocket server (`policy_conda_env: RoboDojo`, zero extra SDK dependencies) maintaining PEAR's official system/environment prompts, multi-turn conversation with preserved thinking, streaming vLLM requests with image UUID caching, and RoboSafeJanus-compatible `llm_transcript.json` export.
- **Persistent vLLM Service (`serving/serve_vllm.sh`)**: serves `mit-han-lab/Qwen3.8-27B-PEAR` (BF16 or NVFP4) + optional `mit-han-lab/Qwen3.8-27B-PEAR-DFlash2` on an OpenAI-compatible endpoint (default `http://127.0.0.1:18090/v1`).

## Starting the Persistent vLLM Backend (Example on RTX PRO 6000 96G)

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHON_BIN=/root/autodl-tmp/venvs/fast_rua_vllm/bin/python \
MODEL_PATH=/root/autodl-fs/model/PEAR/Qwen3.8-27B-PEAR \
DRAFT_MODEL=/root/autodl-fs/model/PEAR/Qwen3.8-27B-PEAR-DFlash2 \
PORT=18090 SERVED_NAME=qwen3_8_27b_pear \
  bash XPolicyLab/policy/PEAR/serving/serve_vllm.sh
```

## Evaluation (RoboSafeJanus S3)

```bash
export PEAR_API_BASE=http://127.0.0.1:18090/v1
export PEAR_MODEL=qwen3_8_27b_pear

OMNI_KIT_ACCEPT_EULA=YES bash scripts/robodojo.sh eval \
  --policy-dir XPolicyLab/policy/PEAR \
  --task heat_bread_microwave --ckpt no-checkpoint \
  --policy-env RoboDojo --action-type joint \
  --variant S3.0-s --eval-num 1 --policy-gpu 0 --env-gpu 1 --seed 0
```

## Key Environment Variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `PEAR_API_BASE` | `http://127.0.0.1:18090/v1` | vLLM OpenAI-compatible base URL |
| `PEAR_MODEL` | `qwen3_8_27b_pear` | Served model name |
| `PEAR_API_KEY` | `local-eval` | Optional Bearer token |
| `PEAR_MAX_TURNS` | `100` | Max VLM turns per episode |
| `PEAR_CONTEXT_LIMIT` | `260096` | Token budget before ending episode (matches PEAR official deploy config) |
| `PEAR_STALL_LIMIT` | `5` | Consecutive stalled/zero turns before stopping (`0` disables) |
| `PEAR_TEMPERATURE` | `1.0` | Sampling temperature |
| `PEAR_TOP_P` | `0.95` | Sampling top-p |
| `PEAR_TOP_K` | `-1` | Sampling top-k |
| `PEAR_REASONING_EFFORT` | `""` (model default) | Optional chat template reasoning effort (`""` / `default` omits it) |
| `PEAR_TIMEOUT_S` | `300` | Per-turn streaming HTTP timeout (seconds) |
