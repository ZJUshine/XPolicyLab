# Fast_RUA

Integrated **Fast-RUA** (`roboterax/Fast-RUA`, 3D `rua_harness` Code-as-Policy agent) as a standard XPolicyLab policy (`Fast_RUA`) for RoboDojo / RoboSafeJanus (`env_cfg_type=arx_x5`, `action_type=joint`, `eval_batch=false`).

## Architecture

- **Policy Server (`policy_conda_env: fast_rua`)**: lightweight Python 3.11 environment running the XPolicyLab WebSocket server, sandboxed Python execution kernel (`rua_harness`), and 3D camera/kinematics tools (`X5A.urdf`). Does not load VLM weights.
- **Persistent VLM Service (`serving/`)**: local OpenAI-compatible vLLM / DFlash2 server (+ optional `local_gateway.py`) serving a Fast-RUA checkpoint (e.g. `Fast-RUA-27B-RL`, `Fast-RUA-27B-SFT`, `Fast-RUA-9B-SFT`).
- **Persistent SAM3 Service (`harness/scripts/sam3_service.sh`)**: optional (recommended) 3D perception grounding service using `facebook/sam3` (`sam3.pt`).

## Installation

```bash
bash XPolicyLab/policy/Fast_RUA/install.sh fast_rua
```

## Starting Persistent Backends (Example on 2x RTX PRO 6000)

```bash
# 1. Start vLLM (+ DFlash2) on GPU 0
CUDA_VISIBLE_DEVICES=0 \
MODEL_PATH=/root/autodl-fs/model/Fast-RUA/Fast-RUA-27B-RL \
DRAFT_MODEL=/root/autodl-fs/model/Fast-RUA/Qwen3.8-27B-DFlash2 \
PORT=18080 SERVED_NAME=fast-rua-qwen27b \
  bash XPolicyLab/policy/Fast_RUA/serving/serve_vllm.sh

# 2. Start local gateway on port 48710 (enforces enable_thinking=false, temperature, top_p)
python XPolicyLab/policy/Fast_RUA/serving/local_gateway.py \
  --port 48710 --model fast-rua-qwen27b \
  --upstream http://127.0.0.1:18080/v1/chat/completions \
  --temperature 1.0 --top-p 0.95

# 3. Start SAM3 segmentation service on GPU 0 (port 18300)
SAM3_PYTHON=/path/to/sam3_env/bin/python \
SAM3_CHECKPOINT_PATH=/root/autodl-fs/model/Fast-RUA/sam3/sam3.pt \
  bash XPolicyLab/policy/Fast_RUA/harness/scripts/sam3_service.sh start 0 18300
```

## Evaluation (RoboSafeJanus)

```bash
export RUA_HARNESS_API_BASE=http://127.0.0.1:48710/v1
export RUA_HARNESS_MODEL=fast-rua-qwen27b
export RUA_HARNESS_SAM3_URL=http://127.0.0.1:18300
export OPENAI_API_KEY=local-eval

OMNI_KIT_ACCEPT_EULA=YES bash scripts/robodojo.sh eval \
  --policy-dir XPolicyLab/policy/Fast_RUA \
  --task heat_bread_microwave --ckpt no-checkpoint \
  --policy-env fast_rua --action-type joint \
  --variant S3.0 --eval-num 1 --policy-gpu 0 --env-gpu 1 --seed 0
```
