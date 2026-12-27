#!/usr/bin/env bash
# Start/stop/status the three persistent Fast-RUA backend services on one GPU (default: GPU 0):
#   1) SAM3 segmentation server       (port 18300)
#   2) vLLM + DFlash2 model server    (port 18080)
#   3) local_gateway.py               (port 48710, enforces enable_thinking=false)
#
# Usage:
#   bash XPolicyLab/policy/Fast_RUA/serving/start_backends.sh start|stop|status
set -euo pipefail

CMD="${1:-status}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
POLICY_DIR="$(cd "${HERE}/.." && pwd)"

GPU="${FAST_RUA_GPU:-0}"
MODEL_ROOT="${FAST_RUA_MODEL_ROOT:-/root/autodl-fs/model/Fast-RUA}"
MODEL_PATH="${MODEL_PATH:-${MODEL_ROOT}/Fast-RUA-27B-RL}"
DRAFT_MODEL="${DRAFT_MODEL:-${MODEL_ROOT}/Qwen3.8-27B-DFlash2}"
SAM3_CKPT="${SAM3_CHECKPOINT_PATH:-${MODEL_ROOT}/sam3/sam3.pt}"
SERVED_NAME="${SERVED_NAME:-fast-rua-qwen27b}"
SPEC_METHOD="${SPEC_METHOD:-dflash}"

VLLM_VENV="${FAST_RUA_VLLM_VENV:-/root/autodl-tmp/venvs/fast_rua_vllm}"
SAM3_VENV="${FAST_RUA_SAM3_VENV:-/root/autodl-tmp/venvs/fast_rua_sam3}"
GW_PYTHON="${FAST_RUA_GW_PYTHON:-/root/autodl-tmp/miniconda3/envs/fast_rua/bin/python}"
LOG_DIR="${FAST_RUA_LOG_DIR:-/root/autodl-tmp/fast_rua_logs}"
GW_RECORDS="${FAST_RUA_GW_RECORDS:-/root/autodl-tmp/fast_rua_gateway_records}"

VLLM_PORT="${VLLM_PORT:-18080}"
GW_PORT="${GW_PORT:-48710}"
SAM3_PORT="${SAM3_PORT:-18300}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.88}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-0.95}"

CU13_HOME="${VLLM_VENV}/lib/python3.12/site-packages/nvidia/cu13"

status_all() {
    echo "=== SAM3 (:${SAM3_PORT}) ==="
    curl -sf --max-time 5 "http://127.0.0.1:${SAM3_PORT}/health" && echo "" || echo "DOWN"
    echo "=== vLLM (:${VLLM_PORT}) ==="
    curl -sf --max-time 5 "http://127.0.0.1:${VLLM_PORT}/v1/models" && echo "" || echo "DOWN"
    echo "=== Gateway (:${GW_PORT}) ==="
    curl -sf --max-time 5 "http://127.0.0.1:${GW_PORT}/" && echo "" || echo "DOWN"
}

stop_all() {
    for name in gateway vllm; do
        pidf="${LOG_DIR}/${name}.pid"
        if [[ -f "$pidf" ]]; then
            pid="$(cat "$pidf" 2>/dev/null || true)"
            if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
                kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
                echo "stopped ${name} (pid=${pid})"
            fi
            rm -f "$pidf"
        fi
    done
    SAM3_PYTHON="${SAM3_VENV}/bin/python" SAM3_CHECKPOINT_PATH="${SAM3_CKPT}" \
        bash "${POLICY_DIR}/harness/scripts/sam3_service.sh" stop "${SAM3_PORT}" || true
}

start_all() {
    mkdir -p "${LOG_DIR}"
    # 1. SAM3
    if ! curl -sf --max-time 5 "http://127.0.0.1:${SAM3_PORT}/health" >/dev/null 2>&1; then
        SAM3_PYTHON="${SAM3_VENV}/bin/python" SAM3_CHECKPOINT_PATH="${SAM3_CKPT}" \
            bash "${POLICY_DIR}/harness/scripts/sam3_service.sh" start "${GPU}" "${SAM3_PORT}"
    fi
    # 2. vLLM (+ DFlash2)
    if ! curl -sf --max-time 5 "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1; then
        setsid env \
            CUDA_VISIBLE_DEVICES="${GPU}" \
            TP_SIZE=1 \
            FLASHINFER_CUDA_ARCH_LIST="${FLASHINFER_CUDA_ARCH_LIST:-12.0}" \
            TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}" \
            CUDA_HOME="${CU13_HOME}" \
            PATH="${VLLM_VENV}/bin:${CU13_HOME}/bin:${PATH}" \
            PYTHON_BIN="${VLLM_VENV}/bin/python" \
            MODEL_PATH="${MODEL_PATH}" \
            DRAFT_MODEL="${DRAFT_MODEL}" \
            SPEC_METHOD="${SPEC_METHOD}" \
            SERVED_NAME="${SERVED_NAME}" \
            HOST=127.0.0.1 PORT="${VLLM_PORT}" \
            GPU_MEM_UTIL="${GPU_MEM_UTIL}" \
            MAX_MODEL_LEN="${MAX_MODEL_LEN}" \
            MAX_NUM_SEQS="${MAX_NUM_SEQS}" \
            TEMPERATURE="${TEMPERATURE}" TOP_P="${TOP_P}" \
            bash "${HERE}/serve_vllm.sh" \
            > "${LOG_DIR}/vllm.log" 2>&1 < /dev/null &
        vllm_pid=$!
        echo "${vllm_pid}" > "${LOG_DIR}/vllm.pid"
        echo "Waiting for vLLM (pid=${vllm_pid}) on :${VLLM_PORT} ..."
        for _ in $(seq 1 300); do
            if curl -sf --max-time 5 "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1; then
                break
            fi
            if ! kill -0 "${vllm_pid}" 2>/dev/null; then
                echo "vLLM exited early; tail ${LOG_DIR}/vllm.log:" >&2
                tail -n 40 "${LOG_DIR}/vllm.log" >&2
                exit 1
            fi
            sleep 2
        done
    fi
    # 3. Gateway
    if ! curl -sf --max-time 5 "http://127.0.0.1:${GW_PORT}/" >/dev/null 2>&1; then
        setsid "${GW_PYTHON}" "${HERE}/local_gateway.py" \
            --host 127.0.0.1 --port "${GW_PORT}" \
            --model "${SERVED_NAME}" \
            --upstream "http://127.0.0.1:${VLLM_PORT}/v1/chat/completions" \
            --records-dir "${GW_RECORDS}" \
            --temperature "${TEMPERATURE}" --top-p "${TOP_P}" \
            > "${LOG_DIR}/gateway.log" 2>&1 < /dev/null &
        echo "$!" > "${LOG_DIR}/gateway.pid"
        sleep 2
    fi
    status_all
}

case "${CMD}" in
    start) start_all ;;
    stop) stop_all ;;
    restart) stop_all; start_all ;;
    status) status_all ;;
    *) echo "Usage: $0 {start|stop|restart|status}" >&2; exit 2 ;;
esac
