#!/bin/bash
# Policy server for Fast_RUA (XPolicyLab ws). Run by RoboDojo with this directory as CWD.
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
policy_name="$(basename "${here}")"

echo "[Fast_RUA server] task=${task_name} seed=${seed} port=${policy_server_port}"

# Activate policy Python environment: support venv path, python binary, or conda env name.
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

# Localhost WS / vLLM / SAM3 connections must bypass HTTP(S)_PROXY.
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost"
export no_proxy="${no_proxy:+${no_proxy},}127.0.0.1,localhost"
# Local vLLM / gateway endpoints accept any non-empty bearer token when no key file exists.
if [[ -z "${OPENAI_API_KEY:-}" && ! -f "${HOME}/.config/rua_harness/api-key" ]]; then
    export OPENAI_API_KEY="local-eval"
fi

exec env \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="${bench_root}:${here}/harness/src${PYTHONPATH:+:${PYTHONPATH}}" \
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
            gpu_id="${policy_gpu_id}"
