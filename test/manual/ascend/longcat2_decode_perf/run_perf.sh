#!/usr/bin/env bash
# Single-host TP8 / attention DP8 / EP1, NEXTN off, decode graph on.
set -eo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CANN_ENV=${CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}
ATB_ENV=${ATB_ENV:-/usr/local/Ascend/nnal/atb/set_env.sh}
SGLANG_SOURCE_ROOT=${SGLANG_SOURCE_ROOT:-$(cd "$SCRIPT_DIR/../../../.." && pwd)}
MODEL_PATH=${MODEL_PATH:-/mnt/share/weight/LongCat-2.0-FP8-perf-e12-tp8}
TOKENIZER_PATH=${TOKENIZER_PATH:-/mnt/share/weight/LongCat-2.0-FP8}
LOG_FILE=${LOG_FILE:-serve_d64k.log}
MODEL_OVERRIDE_ARGS=${MODEL_OVERRIDE_ARGS:-'{"ngram_embedding_use_global_tp": true}'}

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY PYTHONPATH
unset ASCEND_LAUNCH_BLOCKING LC_ROPE_DIR
source "$CANN_ENV"
source "$ATB_ENV"
# set_env.sh supplies pyACL and other vendor Python packages. Retain them.
export PYTHONPATH="$SGLANG_SOURCE_ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export HCCL_SOCKET_IFNAME=${HCCL_SOCKET_IFNAME:-enp34s0f1}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-data0.3001}
export HCCL_OP_EXPANSION_MODE=AI_CPU
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-3000}
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-200}
export SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=1
export SGLANG_SET_CPU_AFFINITY=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export STREAMS_PER_DEVICE=${STREAMS_PER_DEVICE:-32}
export TORCH_NPU_DEVICE_CAPABILITY=8.0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_USE_FIA=1
export SGLANG_NPU_USE_MLAPO=0
export SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8=0

python3 "$SCRIPT_DIR/prepare.py" check --dest "$MODEL_PATH" \
    --model-override-args "$MODEL_OVERRIDE_ARGS"
if [[ "${1:-}" == --check-only ]]; then
    exit 0
fi
if [[ $# != 0 ]]; then
    printf 'Usage: bash run_perf.sh [--check-only]\n' >&2
    exit 2
fi

python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" --tokenizer-path "$TOKENIZER_PATH" \
    --served-model-name LongCat-2.0-perf --quantization fp8 --trust-remote-code \
    --model-loader-extra-config '{"enable_multithread_load": true}' \
    --json-model-override-args "$MODEL_OVERRIDE_ARGS" \
    --device npu --attention-backend ascend --dtype bfloat16 --kv-cache-dtype bf16 \
    --nnodes 1 --node-rank 0 --tp-size 8 --attn-dp-size 8 --enable-dp-lm-head \
    --page-size 128 --mem-fraction-static 0.92 \
    --context-length 69632 --max-total-tokens 98304 \
    --max-running-requests 32 --chunked-prefill-size 8192 \
    --cuda-graph-bs-decode 1 2 4 --stream-interval 1 \
    --decode-log-interval 40 --watchdog-timeout 9000 \
    --host 0.0.0.0 --port "${HTTP_PORT:-10086}" \
    2>&1 | tee "$LOG_FILE"
