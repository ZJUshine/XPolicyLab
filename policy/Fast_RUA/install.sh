#!/usr/bin/env bash
# Install the lightweight policy server environment for Fast_RUA (Python 3.11 conda env).
# Usage:
#   bash XPolicyLab/policy/Fast_RUA/install.sh [ENV_NAME]
set -euo pipefail

ENV_NAME="${1:-fast_rua}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${HERE}/../.." && pwd)"
PIP_INDEX="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"

export CRYPTOGRAPHY_OPENSSL_NO_LEGACY=1
source "$(conda info --base)/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "[Fast_RUA install] creating conda env '${ENV_NAME}' (python=3.11)..."
    conda create -y -n "${ENV_NAME}" python=3.11
fi

PY="$(conda info --base)/envs/${ENV_NAME}/bin/python"
echo "[Fast_RUA install] installing harness requirements into ${ENV_NAME} (${PY})..."
"${PY}" -m pip install -i "${PIP_INDEX}" -r "${HERE}/harness/requirements.txt"
"${PY}" -m pip install -i "${PIP_INDEX}" --no-deps -e "${XPL_ROOT}"
# XPolicyLab server dependencies (in case not pulled by --no-deps)
"${PY}" -m pip install -i "${PIP_INDEX}" h5py scipy msgpack-numpy pydantic

echo "[Fast_RUA install] verifying imports..."
PYTHONPATH="${XPL_ROOT}/..:${HERE}/harness/src" "${PY}" -c "import XPolicyLab, rua_harness, websockets, msgpack, msgpack_numpy, pydantic, httpx, cv2, PIL, yaml; print('Fast_RUA policy env OK:', rua_harness.__version__)"
