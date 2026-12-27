#!/bin/bash
# Policy server for FluxVLA Hierarchical (XPolicyLab ws). Run by RoboDojo with this directory as CWD.
#
# When FLUXVLA_VLA_URL is not explicitly set, this script automatically resolves the task group's
# default low-level VLA checkpoint (Pi_05 safe cotrain model) and launches that VLA policy server
# on the same policy_gpu_id in the background, tearing it down cleanly when this server exits.
set -euo pipefail

bench_name=${1}
task_name=${2}
ckpt_name=${3}
env_cfg_type=${4}
action_type=${5}
seed=${6}
policy_gpu_id=${7}
policy_conda_env=${8}
policy_server_port=${9}
policy_server_host=${10:-"localhost"}

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
xpl_root="$(cd "${here}/../.." && pwd)"
bench_root="$(cd "${xpl_root}/.." && pwd)"
utils="${xpl_root}/utils"
policy_name="$(basename "${here}")"

# Activate policy Python environment: support python binary, venv dir, or conda env name.
if [[ -x "${policy_conda_env}" && ! -d "${policy_conda_env}" ]]; then
    PY_BIN="${policy_conda_env}"
elif [[ -x "${policy_conda_env}/bin/python" ]]; then
    PY_BIN="${policy_conda_env}/bin/python"
elif [[ -x "${here}/.venv/bin/python" && "${policy_conda_env}" == "uv" ]]; then
    PY_BIN="${here}/.venv/bin/python"
else
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${policy_conda_env}"
    PY_BIN="python"
fi

# Localhost WS connections (sim client + downstream VLA server) must bypass HTTP(S)_PROXY.
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost"
export no_proxy="${no_proxy:+${no_proxy},}127.0.0.1,localhost"

VLA_PID=""
SERVER_PID=""

_kill_tree() {
    local pid=$1
    local sig=${2:-TERM}
    local child
    while read -r child; do
        [[ -n "${child}" ]] || continue
        _kill_tree "${child}" "${sig}"
    done < <(pgrep -P "${pid}" 2>/dev/null || true)
    kill "-${sig}" "${pid}" 2>/dev/null || true
}

cleanup() {
    trap '' EXIT INT TERM
    for pid in "${SERVER_PID}" "${VLA_PID}"; do
        [[ -n "${pid}" ]] || continue
        _kill_tree "${pid}" TERM
    done
    local _i
    for _i in 1 2 3 4 5; do
        local alive=0
        for pid in "${SERVER_PID}" "${VLA_PID}"; do
            if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
                alive=1
            fi
        done
        [[ "${alive}" -eq 0 ]] && break
        sleep 0.2
    done
    for pid in "${SERVER_PID}" "${VLA_PID}"; do
        [[ -n "${pid}" ]] || continue
        _kill_tree "${pid}" KILL
    done
}
trap cleanup EXIT INT TERM

if [[ -z "${FLUXVLA_VLA_URL:-}" ]]; then
    resolved_vars="$(
        PYTHONPATH="${bench_root}${PYTHONPATH:+:${PYTHONPATH}}" \
        "${PY_BIN}" -m XPolicyLab.policy.FluxVLA.vla_resolver \
            --task "${task_name}" \
            --bench-root "${bench_root}" \
            --env-cfg "${env_cfg_type}" \
            --seed "${seed}" \
            --shell
    )"
    eval "${resolved_vars}"

    vla_dir="${xpl_root}/policy/${VLA_POLICY}"
    if [[ ! -f "${vla_dir}/setup_eval_policy_server.sh" ]]; then
        echo "[FluxVLA server][ERROR] low-level VLA server script not found: ${vla_dir}/setup_eval_policy_server.sh" >&2
        exit 1
    fi

    vla_port="$(bash "${utils}/get_free_port.sh")"
    echo "[FluxVLA server] auto-launching low-level VLA: policy=${VLA_POLICY} key=${VLA_SOURCE_KEY} ckpt=${VLA_CKPT} env=${VLA_ENV} gpu=${policy_gpu_id} port=${vla_port}"
    (
        cd "${vla_dir}" && exec bash setup_eval_policy_server.sh \
            "${bench_name}" \
            "${task_name}" \
            "${VLA_CKPT}" \
            "${env_cfg_type}" \
            "${VLA_ACTION_TYPE}" \
            "${seed}" \
            "${policy_gpu_id}" \
            "${VLA_ENV}" \
            "${vla_port}" \
            "127.0.0.1"
    ) &
    VLA_PID=$!

    bash "${utils}/wait_for_policy_server.sh" 127.0.0.1 "${vla_port}" "${VLA_PID}" "FluxVLA low-level ${VLA_POLICY} server" 600
    export FLUXVLA_VLA_URL="ws://127.0.0.1:${vla_port}"
    export FLUXVLA_RESOLVED_VLA_POLICY="${VLA_POLICY}"
    export FLUXVLA_RESOLVED_VLA_CKPT="${VLA_CKPT}"
    export FLUXVLA_RESOLVED_VLA_SOURCE_KEY="${VLA_SOURCE_KEY}"
    export FLUXVLA_RESOLVED_VLA_ACTION_TYPE="${VLA_ACTION_TYPE}"
fi

echo "[FluxVLA server] task=${task_name} seed=${seed} port=${policy_server_port} vla_url=${FLUXVLA_VLA_URL} planner_model=${FLUXVLA_PLANNER_MODEL:-${OPENAI_PLANNER_MODEL:-<deploy.yml>}}"

env \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="${bench_root}${PYTHONPATH:+:${PYTHONPATH}}" \
    CUDA_VISIBLE_DEVICES="${policy_gpu_id}" \
    "${PY_BIN}" "${xpl_root}/setup_policy_server.py" \
        --config_path "${here}/deploy.yml" \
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
            gpu_id="${policy_gpu_id}" &
SERVER_PID=$!
wait "${SERVER_PID}"
