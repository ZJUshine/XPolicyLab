#!/usr/bin/env bash
set -euo pipefail

bench_name=$1
task_name=$2
ckpt_name=$3
env_cfg_type=$4
action_type=$5
seed=$6
policy_gpu_id=$7
policy_env=${8:-RoboDojo}
policy_server_port=$9
policy_server_host=${10:-localhost}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"
policy_name="${XPL_POLICY_NAME:-$(basename "${SCRIPT_DIR}")}"
yaml_file="${XPL_DEPLOY_YML:-${SCRIPT_DIR}/deploy.yml}"

# Load .env.x2robot for any unset WALLX_* vars (process env takes precedence).
if [[ -f "${BENCH_ROOT}/.env.x2robot" ]]; then
    _save_key="${WALLX_API_KEY:-}"
    _save_url="${WALLX_WS_URL:-}"
    _save_emb="${WALLX_EMBODIMENT:-}"
    set -a
    # shellcheck source=/dev/null
    source "${BENCH_ROOT}/.env.x2robot"
    set +a
    [[ -n "${_save_key}" ]] && export WALLX_API_KEY="${_save_key}"
    [[ -n "${_save_url}" ]] && export WALLX_WS_URL="${_save_url}"
    [[ -n "${_save_emb}" ]] && export WALLX_EMBODIMENT="${_save_emb}"
fi

cd "${XPL_ROOT}"
action_dim=$(bash "${UTILS_DIR}/get_action_dim.sh" "${BENCH_ROOT}" "${env_cfg_type}")

if [[ "${policy_env}" == "uv" ]]; then
    policy_env="RoboDojo"
fi

if [[ -x "${policy_env}/bin/python" ]]; then
    PYTHON_BIN="${policy_env}/bin/python"
    PATH="${policy_env}/bin:${PATH}"
    export PATH CONDA_PREFIX="${policy_env}"
else
    # shellcheck source=/dev/null
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${policy_env}"
    PYTHON_BIN="$(command -v python)"
fi

if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "[SERVER][ERROR] Python not found: ${PYTHON_BIN}" >&2
    exit 1
fi

echo "[SERVER] policy=${policy_name}, task=${task_name}, port=${policy_server_port}, python=${PYTHON_BIN}"
exec env \
    PYTHONUNBUFFERED=1 \
    PYTHONWARNINGS=ignore::UserWarning \
    PYTHONPATH="${BENCH_ROOT}" \
    CUDA_VISIBLE_DEVICES="" \
    "${PYTHON_BIN}" "${XPL_ROOT}/setup_policy_server.py" \
        --config_path "${yaml_file}" \
        --overrides \
            port="${policy_server_port}" \
            host="${policy_server_host}" \
            bench_name="${bench_name}" \
            task_name="${task_name}" \
            ckpt_name="${ckpt_name}" \
            env_cfg_type="${env_cfg_type}" \
            seed="${seed}" \
            policy_name="${policy_name}" \
            action_type="${action_type}" \
            action_dim="${action_dim}"
