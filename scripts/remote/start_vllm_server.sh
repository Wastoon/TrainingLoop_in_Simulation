#!/usr/bin/env bash
set -euo pipefail

# Helper to launch local OpenAI-compatible vLLM VLM server for S2 reasoning.
# Defaults are tuned for Tesla V100-SXM2-32GB (Volta sm_70, float16) co-running with Genesis.
#
# Usage:
#   bash scripts/remote/start_vllm_server.sh
#   bash scripts/remote/start_vllm_server.sh --background /tmp/vllm_qwen2vl.log

VLLM_BIN="${VLLM_BIN:-vllm}"
VLLM_MODEL="${VLLM_MODEL:-Qwen/Qwen2-VL-7B-Instruct}"
VLLM_SERVED_NAME="${VLLM_SERVED_NAME:-}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_DTYPE="${VLLM_DTYPE:-float16}"
VLLM_GPU_UTIL="${VLLM_GPU_UTIL:-0.50}"
VLLM_MAX_LEN="${VLLM_MAX_LEN:-8192}"
VLLM_MM_LIMIT="${VLLM_MM_LIMIT-image=4}"
VLLM_TOOL_PARSER="${VLLM_TOOL_PARSER:-hermes}"
VLLM_GUIDED_BACKEND="${VLLM_GUIDED_BACKEND:-}"
VLLM_CHAT_TEMPLATE="${VLLM_CHAT_TEMPLATE:-}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-120}"

BACKGROUND_LOG=""
if [[ "${1:-}" == "--background" ]]; then
  BACKGROUND_LOG="${2:-/tmp/vllm_server.log}"
fi

CMD=(
  "${VLLM_BIN}" serve "${VLLM_MODEL}"
  --host "${VLLM_HOST}"
  --port "${VLLM_PORT}"
  --dtype "${VLLM_DTYPE}"
  --gpu-memory-utilization "${VLLM_GPU_UTIL}"
  --max-model-len "${VLLM_MAX_LEN}"
  --enable-auto-tool-choice
  --tool-call-parser "${VLLM_TOOL_PARSER}"
)

if [[ -n "${VLLM_SERVED_NAME}" ]]; then
  CMD+=(--served-model-name "${VLLM_SERVED_NAME}")
fi
if [[ -n "${VLLM_MM_LIMIT}" ]]; then
  CMD+=(--limit-mm-per-prompt "${VLLM_MM_LIMIT}")
fi
if [[ -n "${VLLM_GUIDED_BACKEND}" ]]; then
  CMD+=(--guided-decoding-backend "${VLLM_GUIDED_BACKEND}")
fi
if [[ -n "${VLLM_CHAT_TEMPLATE}" ]]; then
  CMD+=(--chat-template "${VLLM_CHAT_TEMPLATE}")
fi

if [[ -z "${BACKGROUND_LOG}" ]]; then
  exec "${CMD[@]}"
fi

nohup "${CMD[@]}" > "${BACKGROUND_LOG}" 2>&1 < /dev/null &
PID=$!
echo "Started vLLM PID=${PID}, log=${BACKGROUND_LOG}"

HEALTH_URL="http://${VLLM_HOST}:${VLLM_PORT}/v1/models"
ELAPSED=0
while (( ELAPSED < READY_TIMEOUT_S )); do
  if ! kill -0 "${PID}" 2>/dev/null; then
    echo "vLLM exited prematurely (PID=${PID}). Tail of ${BACKGROUND_LOG}:" >&2
    tail -n 40 "${BACKGROUND_LOG}" >&2 || true
    exit 1
  fi
  if curl -sf "${HEALTH_URL}" >/dev/null 2>&1; then
    echo "vLLM ready at ${HEALTH_URL} (PID=${PID}, elapsed=${ELAPSED}s)"
    exit 0
  fi
  sleep 2
  ELAPSED=$((ELAPSED + 2))
done

echo "Timed out waiting for vLLM at ${HEALTH_URL} after ${READY_TIMEOUT_S}s" >&2
tail -n 40 "${BACKGROUND_LOG}" >&2 || true
exit 1

