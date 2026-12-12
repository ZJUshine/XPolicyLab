#!/usr/bin/env bash
# GPT_6_Astra_Direct_EEF holds no VLA checkpoint. Install the client-side
# provider dependencies into the Python that runs the RoboDojo client.
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "[INSTALL][ERROR] usage: bash install.sh /path/to/python" >&2
    exit 1
fi

python_bin=$1
if [[ ! -x "${python_bin}" ]]; then
    if ! command -v "${python_bin}" >/dev/null 2>&1; then
        echo "[INSTALL][ERROR] Python not found: ${python_bin}" >&2
        exit 1
    fi
    python_bin="$(command -v "${python_bin}")"
fi

# RoboDojo's isaacsim-kernel pins Pillow==11.3.0, idna==3.10 and
# typing_extensions==4.12.2. Do not let uv/resolvers upgrade those in that env;
# the adapter only needs Image.fromarray(...).save(JPEG), so 11.3.0 is enough.
# cap pillow below 12 so the resolver can never break the Isaac pin
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "${python_bin}" "openai==3.8.0" "pillow>=11.3.0,<12"
else
  "${python_bin}" -m pip install "openai==3.8.0" "pillow>=11.3.0,<12"
fi

echo "[INSTALL] GPT_6_Astra_Direct_EEF uses openai==3.8.0 and pillow>=11.3.0 in the eval client."
echo "[INSTALL] Set ARK_API_KEY before evaluating. L4_INSPECT_PLANNER defaults to astra (gpt-6-astra)."
