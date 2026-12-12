#!/bin/bash
set -euo pipefail

bench_name=$1
task_name=$2
ckpt_name=$3
env_cfg_type=$4
action_type=$5
seed=$6
policy_gpu_id=$7
policy_env=${8:-uv}
policy_server_port=$9
policy_server_host=${10:-"localhost"}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
YAML_FILE="${SCRIPT_DIR}/deploy.yml"

base_policy="${XPL_HIERARCHICAL_BASE_POLICY:-}"
if [[ -z "${base_policy}" ]]; then
    base_policy="$(python3 -c 'import yaml, sys; print((yaml.safe_load(open(sys.argv[1], encoding="utf-8")) or {}).get("base_policy_name", "Pi_05"))' "${YAML_FILE}" 2>/dev/null || echo "Pi_05")"
fi

BASE_SCRIPT="${XPL_ROOT}/policy/${base_policy}/setup_eval_policy_server.sh"
if [[ ! -f "${BASE_SCRIPT}" ]]; then
    echo "[Hierarchical_Agent][ERROR] base policy server script not found: ${BASE_SCRIPT}" >&2
    exit 1
fi

echo "[Hierarchical_Agent][SERVER] delegating low-level VLA server to ${base_policy}"
exec bash "${BASE_SCRIPT}" \
    "${bench_name}" \
    "${task_name}" \
    "${ckpt_name}" \
    "${env_cfg_type}" \
    "${action_type}" \
    "${seed}" \
    "${policy_gpu_id}" \
    "${policy_env}" \
    "${policy_server_port}" \
    "${policy_server_host}"
