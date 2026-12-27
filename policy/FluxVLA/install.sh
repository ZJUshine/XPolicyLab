#!/usr/bin/env bash
# Install the FluxVLA Hierarchical policy server environment (Python 3.11 conda env)
# and clone upstream FluxVLA/FluxVLA as an independent source dependency.
#
# Usage:
#   bash XPolicyLab/policy/FluxVLA/install.sh [ENV_NAME]
#
# Optional environment variables:
#   FLUXVLA_REPO_URL   Upstream git URL (default: https://github.com/FluxVLA/FluxVLA.git)
#   FLUXVLA_GIT_REF    Branch / tag / commit to check out (default: main)
#   FLUXVLA_SRC_DIR    Existing local FluxVLA checkout to link/use instead of cloning
#   PIP_INDEX_URL      PyPI index mirror (default: Tsinghua mirror)
set -euo pipefail

ENV_NAME="${1:-fluxvla}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${HERE}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
PIP_INDEX="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
FLUXVLA_REPO_URL="${FLUXVLA_REPO_URL:-https://github.com/FluxVLA/FluxVLA.git}"
FLUXVLA_GIT_REF="${FLUXVLA_GIT_REF:-main}"
TARGET_SRC="${HERE}/fluxvla_src"

if [[ -n "${FLUXVLA_SRC_DIR:-}" ]]; then
    if [[ ! -f "${FLUXVLA_SRC_DIR}/fluxvla/planning/openai.py" ]]; then
        echo "[FluxVLA install] ERROR: FLUXVLA_SRC_DIR=${FLUXVLA_SRC_DIR} does not contain fluxvla/planning/openai.py" >&2
        exit 1
    fi
    SRC_DIR="$(cd "${FLUXVLA_SRC_DIR}" && pwd)"
    echo "[FluxVLA install] using existing FluxVLA checkout: ${SRC_DIR}"
    if [[ "${SRC_DIR}" != "${TARGET_SRC}" ]]; then
        ln -sfn "${SRC_DIR}" "${TARGET_SRC}"
    fi
elif [[ -d "${TARGET_SRC}/.git" ]]; then
    echo "[FluxVLA install] updating existing FluxVLA checkout in ${TARGET_SRC}..."
    git -C "${TARGET_SRC}" fetch --depth 1 origin "${FLUXVLA_GIT_REF}"
    git -C "${TARGET_SRC}" checkout FETCH_HEAD
    SRC_DIR="${TARGET_SRC}"
else
    echo "[FluxVLA install] cloning ${FLUXVLA_REPO_URL} (${FLUXVLA_GIT_REF}) -> ${TARGET_SRC}..."
    git clone --depth 1 --branch "${FLUXVLA_GIT_REF}" "${FLUXVLA_REPO_URL}" "${TARGET_SRC}"
    SRC_DIR="${TARGET_SRC}"
fi

export CRYPTOGRAPHY_OPENSSL_NO_LEGACY=1
source "$(conda info --base)/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "[FluxVLA install] creating conda env '${ENV_NAME}' (python=3.11)..."
    conda create -y -n "${ENV_NAME}" python=3.11
fi

PY="$(conda info --base)/envs/${ENV_NAME}/bin/python"
echo "[FluxVLA install] installing lightweight policy server deps into ${ENV_NAME} (${PY})..."
"${PY}" -m pip install -i "${PIP_INDEX}" \
    numpy pillow pyyaml websockets msgpack msgpack-numpy pydantic h5py scipy opencv-python-headless
"${PY}" -m pip install -i "${PIP_INDEX}" --no-deps -e "${XPL_ROOT}"

echo "[FluxVLA install] verifying upstream FluxVLA planning/harness + XPolicyLab adapter..."
PYTHONPATH="${BENCH_ROOT}" FLUXVLA_SRC_DIR="${SRC_DIR}" "${PY}" -c "
import cv2, XPolicyLab
from XPolicyLab.client_server.tcp.model_server import ModelServer
from XPolicyLab.client_server.ws.model_server import PolicyServer
from XPolicyLab.policy.FluxVLA.fluxvla_loader import load_fluxvla_modules
from XPolicyLab.policy.FluxVLA.catalog_builder import load_group_subtasks
mods = load_fluxvla_modules()
group, entries = load_group_subtasks('heat_canned_cola_microwave')
print('FluxVLA policy env OK:', mods.src_root, 'planner=', mods.OpenAISubtaskPlanner.__name__, 'harness=', mods.AgentHarness.__name__)
print('Sample group catalog:', group, [e.instruction for e in entries])
"
