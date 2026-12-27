#!/usr/bin/env bash
# Serve mit-han-lab/Qwen3.8-27B-PEAR (BF16 or NVFP4) with vLLM in thinking mode.
# Supports DFlash2 speculative decoding (default) or standard vLLM (SPEC_METHOD=none).
set -euo pipefail

: "${MODEL_PATH:?Set MODEL_PATH to a local HuggingFace checkpoint directory (e.g. /root/autodl-fs/model/PEAR/Qwen3.8-27B-PEAR)}"
SERVED_NAME=${SERVED_NAME:-qwen3_8_27b_pear}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-18090}
DTYPE=${DTYPE:-bfloat16}
KV_CACHE_DTYPE=${KV_CACHE_DTYPE:-auto}      # auto | fp8_e4m3 | fp8
MAX_MODEL_LEN=${MAX_MODEL_LEN:-260096}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-8}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-8192}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.88}
MAX_IMAGES=${MAX_IMAGES:-1016}
TEMPERATURE=${TEMPERATURE:-1.0}
TOP_P=${TOP_P:-0.95}
TOP_K=${TOP_K:--1}
REPETITION_PENALTY=${REPETITION_PENALTY:-1.0}
SPEC_METHOD=${SPEC_METHOD:-dflash}          # dflash (default) | none
DRAFT_MODEL=${DRAFT_MODEL:-}
NUM_SPECULATIVE_TOKENS=${NUM_SPECULATIVE_TOKENS:-7}
PYTHON_BIN=${PYTHON_BIN:-python3}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export VLLM_HTTP_TIMEOUT_KEEP_ALIVE=${VLLM_HTTP_TIMEOUT_KEEP_ALIVE:-90}

# Prepend the vLLM venv bin directory so ninja and other build/runtime helpers are on PATH
_PY_BIN_DIR=$(dirname "$PYTHON_BIN")
if [[ -d "$_PY_BIN_DIR" && "$_PY_BIN_DIR" != "." ]]; then
  export PATH="${_PY_BIN_DIR}:${PATH}"
fi

# Prefer bundled CUDA 13 toolkit inside the vLLM Python env (needed for SM 12.x / Blackwell FlashInfer JIT)
if [[ -z "${CUDA_HOME:-}" ]]; then
  _CU13_DIR=$("$PYTHON_BIN" -c "import os, sysconfig; p=os.path.join(sysconfig.get_paths()['purelib'], 'nvidia', 'cu13'); print(p if os.path.isdir(os.path.join(p, 'bin')) else '')" 2>/dev/null || true)
  if [[ -n "$_CU13_DIR" ]]; then
    export CUDA_HOME="$_CU13_DIR"
    export PATH="${_CU13_DIR}/bin:${PATH}"
    export LD_LIBRARY_PATH="${_CU13_DIR}/lib:${LD_LIBRARY_PATH:-}"
  fi
fi

if [[ -z "${TP_SIZE:-}" ]]; then
  IFS=',' read -ra _DEVS <<< "$CUDA_VISIBLE_DEVICES"
  TP_SIZE=${#_DEVS[@]}
fi

EXTRA_ARGS=(
  --mamba-cache-mode align
  --enable-prefix-caching
  --enable-chunked-prefill
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,4,8,256,512,768,1024,1536,2048,3072,4096]}'
)

# Pass --prefix-cache-retention-interval None when supported by this vLLM build (keeps GDN Mamba state at all boundaries)
if "$PYTHON_BIN" -m vllm.entrypoints.cli.main serve --help 2>/dev/null | grep -q -- "--prefix-cache-retention-interval"; then
  EXTRA_ARGS+=(--prefix-cache-retention-interval None)
fi

case "$SPEC_METHOD" in
  dflash)
    if [[ -z "$DRAFT_MODEL" || ! -d "$DRAFT_MODEL" ]]; then
      echo "Error: SPEC_METHOD=dflash requires an existing DRAFT_MODEL directory (mit-han-lab/Qwen3.8-27B-PEAR-DFlash2)." >&2
      echo "Or run with SPEC_METHOD=none." >&2
      exit 1
    fi
    EXTRA_ARGS+=(
      --block-size 128
      --safetensors-load-strategy prefetch
      --speculative-config "{\"method\":\"dflash\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS},\"draft_sample_method\":\"probabilistic\",\"model\":\"${DRAFT_MODEL}\"}"
    )
    ;;
  none|"")
    ;;
  *)
    echo "Error: unknown SPEC_METHOD='$SPEC_METHOD' (expected: dflash | none)" >&2
    exit 1
    ;;
esac

exec "$PYTHON_BIN" -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
    --served-model-name "$SERVED_NAME" \
    --host "$HOST" \
    --port "$PORT" \
    --tensor-parallel-size "$TP_SIZE" \
    --dtype "$DTYPE" \
    --kv-cache-dtype "$KV_CACHE_DTYPE" \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --limit-mm-per-prompt "{\"image\":${MAX_IMAGES}}" \
    --skip-mm-profiling \
    --reasoning-parser qwen3 \
    --default-chat-template-kwargs '{"enable_thinking":true}' \
    --generation-config vllm \
    --override-generation-config "{\"temperature\":${TEMPERATURE},\"top_p\":${TOP_P},\"top_k\":${TOP_K},\"repetition_penalty\":${REPETITION_PENALTY}}" \
    "${EXTRA_ARGS[@]}" \
    "$@"
