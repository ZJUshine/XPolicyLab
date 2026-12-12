#!/bin/bash
set -euo pipefail
bench_name=$1
task_name=$2
ckpt_name=$3
env_cfg_type=$4
action_type=$5
seed=$6
policy_gpu_id=$7
policy_conda_env=$8
policy_server_port=$9
policy_server_host=${10:-"localhost"}
config_name=${11:-robotwin30_train}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"

policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"

if [[ "${ckpt_name}" = /* ]]; then
    CHECKPOINT_PATH="${ckpt_name}"
else
    CHECKPOINT_PATH="${XPL_ROOT}/policy/${policy_name}/checkpoints/${ckpt_name}"
fi

BASE_MODEL_PATH="${LINGBOT_VA_BASE_MODEL_PATH:-}"
if [[ -z "${BASE_MODEL_PATH}" ]]; then
    BASE_MODEL_PATH=$(python - <<PY
import yaml
cfg = yaml.safe_load(open("${yaml_file}", encoding="utf-8"))
print(cfg.get("base_model_path") or "")
PY
)
fi
if [[ -z "${BASE_MODEL_PATH}" ]]; then
    echo "[SERVER][ERROR] base model path not set. Set LINGBOT_VA_BASE_MODEL_PATH env or base_model_path in deploy.yml." >&2
    exit 1
fi

action_dim=$(bash "${UTILS_DIR}/get_action_dim.sh" "${BENCH_ROOT}" "${env_cfg_type}")

echo "[SERVER] policy=${policy_name}, task=${task_name}, policy_server_port=${policy_server_port}, action_dim=${action_dim}"
echo "[SERVER] checkpoint_path=${CHECKPOINT_PATH}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${policy_conda_env}"

forward_master_port="${LINGBOT_VA_FORWARD_MASTER_PORT:-$(bash "${UTILS_DIR}/get_free_port.sh")}"
export MASTER_ADDR=127.0.0.1
export MASTER_PORT="${forward_master_port}"
export RANK=0
export LOCAL_RANK=0
export WORLD_SIZE=1

# Upstream LingBot VA server (launch_wan_va_server.sh) address.
# Override via env vars VA_SERVER_HOST / VA_SERVER_PORT; otherwise fall back
# to deploy.yml's va_server_host / va_server_port.
OVERRIDE_LIST=(
    port="${policy_server_port}"
    host="${policy_server_host}"
    bench_name="${bench_name}"
    task_name="${task_name}"
    ckpt_name="${ckpt_name}"
    env_cfg_type="${env_cfg_type}"
    env_cfg="${env_cfg_type}"
    seed="${seed}"
    policy_name="${policy_name}"
    action_type="${action_type}"
    action_dim="${action_dim}"
    checkpoint_path="${CHECKPOINT_PATH}"
    base_model_path="${BASE_MODEL_PATH}"
    config_name="${config_name}"
)

# ---------------------------------------------------------------------------
# wan_va backend. eval.sh launches it itself and exports VA_SERVER_HOST /
# VA_SERVER_PORT; LINGBOT_VA_VA_PORT points at an already-running one. When
# neither is set (e.g. RoboDojo's run_policy_eval.sh, which calls this script
# directly), launch a private backend here, so the forward server never blocks
# forever on an endpoint nobody started.
# ---------------------------------------------------------------------------
VA_SERVER_PID=""
VA_MERGED_DIR=""
if [[ -z "${VA_SERVER_PORT:-}" && -n "${LINGBOT_VA_VA_PORT:-}" ]]; then
    VA_SERVER_HOST="${LINGBOT_VA_VA_HOST:-127.0.0.1}"
    VA_SERVER_PORT="${LINGBOT_VA_VA_PORT}"
    echo "[SERVER] using external wan_va server at ${VA_SERVER_HOST}:${VA_SERVER_PORT}"
elif [[ -z "${VA_SERVER_PORT:-}" ]]; then
    # Same checkpoint precedence as eval.sh.
    run_dir_name="${bench_name}-${ckpt_name}-${env_cfg_type}-${action_type}-${seed}"
    if [[ -n "${LINGBOT_VA_CHECKPOINT_PATH:-}" ]]; then
        VA_CHECKPOINT_PATH="${LINGBOT_VA_CHECKPOINT_PATH}"
    elif [[ "${ckpt_name}" == /* ]]; then
        VA_CHECKPOINT_PATH="${ckpt_name}"
    elif [[ "${ckpt_name}" == */* ]]; then
        VA_CHECKPOINT_PATH="${SCRIPT_DIR}/${ckpt_name}"
    elif [[ -d "${SCRIPT_DIR}/checkpoints/${run_dir_name}" ]]; then
        VA_CHECKPOINT_PATH="${SCRIPT_DIR}/checkpoints/${run_dir_name}"
    else
        VA_CHECKPOINT_PATH="${SCRIPT_DIR}/checkpoints/${ckpt_name}"
    fi

    VA_SERVER_HOST=127.0.0.1
    VA_SERVER_PORT=$(bash "${UTILS_DIR}/get_free_port.sh")
    va_master_port=$(bash "${UTILS_DIR}/get_free_port.sh")
    # Per-run merged dir: the shared .merged_ckpt is rebuilt (rmtree) on every
    # launch, so concurrent evals of different checkpoints would clobber it.
    VA_MERGED_DIR="${SCRIPT_DIR}/.merged_ckpt_runs/${VA_SERVER_PORT}"

    echo "[SERVER] launch wan_va backend, endpoint=${VA_SERVER_HOST}:${VA_SERVER_PORT}"
    echo "[SERVER]   checkpoint_path=${VA_CHECKPOINT_PATH}"
    echo "[SERVER]   config_name=${config_name}, gpu=${policy_gpu_id}, master_port=${va_master_port}"

    # setsid: own process group, so cleanup can reap the whole torchrun tree.
    # Env is already activated above (conda activate ${policy_conda_env}).
    setsid env \
        CHECKPOINT_PATH="${VA_CHECKPOINT_PATH}" \
        BASE_MODEL_PATH="${BASE_MODEL_PATH}" \
        CONFIG_NAME="${config_name}" \
        MASTER_PORT="${va_master_port}" \
        LINGBOT_VA_MERGED_DIR="${VA_MERGED_DIR}" \
        bash "${SCRIPT_DIR}/launch_wan_va_server.sh" "${policy_gpu_id}" "${VA_SERVER_PORT}" &
    VA_SERVER_PID=$!
fi

FORWARD_PID=""
cleanup() {
    trap '' EXIT INT TERM
    if [[ -n "${FORWARD_PID}" ]]; then
        kill -TERM "${FORWARD_PID}" 2>/dev/null || true
    fi
    if [[ -n "${VA_SERVER_PID}" ]]; then
        echo "[SERVER] kill wan_va backend group ${VA_SERVER_PID}"
        kill -TERM "-${VA_SERVER_PID}" 2>/dev/null || true
    fi
    # Remove the merged dir (symlinks only) before waiting: the caller
    # (run_policy_eval.sh) escalates to KILL after ~1s, which would skip it.
    if [[ -n "${VA_MERGED_DIR}" ]]; then
        rm -rf "${VA_MERGED_DIR}"
    fi
    if [[ -n "${VA_SERVER_PID}" ]]; then
        for _ in 1 2 3 4 5 6 7 8 9 10; do
            kill -0 "-${VA_SERVER_PID}" 2>/dev/null || break
            sleep 1
        done
        kill -KILL "-${VA_SERVER_PID}" 2>/dev/null || true
    fi
}

if [[ -n "${VA_SERVER_PID}" ]]; then
    trap cleanup EXIT
    trap 'exit 143' INT TERM
    # Weights load before the backend binds; the forward server connects in
    # its constructor, so it must start only after the backend is listening.
    bash "${UTILS_DIR}/wait_for_policy_server.sh" \
        "${VA_SERVER_HOST}" \
        "${VA_SERVER_PORT}" \
        "${VA_SERVER_PID}" \
        "wan_va server" \
        "${LINGBOT_VA_VA_TIMEOUT:-1500}"
fi

if [[ -n "${VA_SERVER_HOST:-}" ]]; then
    OVERRIDE_LIST+=("va_server_host=${VA_SERVER_HOST}")
    echo "[SERVER] override va_server_host=${VA_SERVER_HOST}"
fi
if [[ -n "${VA_SERVER_PORT:-}" ]]; then
    OVERRIDE_LIST+=("va_server_port=${VA_SERVER_PORT}")
    echo "[SERVER] override va_server_port=${VA_SERVER_PORT}"
fi

FORWARD_CMD=(
    env
    PYTHONWARNINGS=ignore::UserWarning
    CUDA_VISIBLE_DEVICES="${policy_gpu_id}"
    python "${XPL_ROOT}/setup_policy_server.py"
        --config_path "${yaml_file}"
        --overrides
            "${OVERRIDE_LIST[@]}"
)

if [[ -z "${VA_SERVER_PID}" ]]; then
    exec "${FORWARD_CMD[@]}"
fi

# Backend launched here: keep this shell alive so cleanup reaps the backend
# when the forward server exits or the caller terminates us.
"${FORWARD_CMD[@]}" &
FORWARD_PID=$!
set +e
wait "${FORWARD_PID}"
status=$?
set -e
FORWARD_PID=""
exit "${status}"
