#!/bin/bash
# Verify that the policy server environment (RoboDojo conda env by default) has PEAR's
# minimal runtime dependencies (PIL, numpy, websockets, pyyaml). No extra SDK required.
set -euo pipefail

ENV_NAME=${1:-RoboDojo}

if [[ -x "${ENV_NAME}" && ! -d "${ENV_NAME}" ]]; then
    PY_BIN="${ENV_NAME}"
elif [[ -x "${ENV_NAME}/bin/python" ]]; then
    PY_BIN="${ENV_NAME}/bin/python"
else
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${ENV_NAME}"
    PY_BIN="python"
fi

"${PY_BIN}" -c "import PIL, numpy, websockets.asyncio.server, yaml; print('[PEAR install] environment OK:', '${ENV_NAME}')"
