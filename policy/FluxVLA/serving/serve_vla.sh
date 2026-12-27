#!/usr/bin/env bash
# Start a persistent multi-client low-level XPolicyLab VLA server (default: Pi_05)
# to serve as FluxVLA Hierarchical's System-1 action executor (Plan B).
#
# Usage:
#   GPU_ID=0 PORT=18600 \
#   LOW_LEVEL_POLICY=Pi_05 \
#   TASK=heat_bread_microwave \
#   CKPT=RoboSafeJanus-heat_sealed_food_microwave_safe_tasks-arx_x5-joint-0 \
#   POLICY_ENV=uv \
#     bash XPolicyLab/policy/FluxVLA/serving/serve_vla.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_ROOT="$(cd "${HERE}/../../../.." && pwd)"

LOW_LEVEL_POLICY="${LOW_LEVEL_POLICY:-Pi_05}"
TASK="${TASK:?Set TASK=<task_name>}"
CKPT="${CKPT:?Set CKPT=<ckpt_name>}"
POLICY_ENV="${POLICY_ENV:-uv}"
ACTION_TYPE="${ACTION_TYPE:-joint}"
ENV_CFG="${ENV_CFG:-arx_x5}"
SEED="${SEED:-0}"
GPU_ID="${GPU_ID:-0}"
PORT="${PORT:-18600}"
HOST="${HOST:-127.0.0.1}"

echo "[FluxVLA serve_vla] policy=${LOW_LEVEL_POLICY} ckpt=${CKPT} gpu=${GPU_ID} ws://${HOST}:${PORT}"
exec bash "${BENCH_ROOT}/scripts/robodojo.sh" server \
    --policy-dir "${BENCH_ROOT}/XPolicyLab/policy/${LOW_LEVEL_POLICY}" \
    --task "${TASK}" \
    --ckpt "${CKPT}" \
    --policy-env "${POLICY_ENV}" \
    --env-cfg "${ENV_CFG}" \
    --action-type "${ACTION_TYPE}" \
    --seed "${SEED}" \
    --policy-gpu "${GPU_ID}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --multi-client
