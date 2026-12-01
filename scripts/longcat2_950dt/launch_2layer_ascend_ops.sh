#!/usr/bin/env bash
# Single-node 8-card Ascend 950DT launcher for truncated (default 8-layer) LongCat-2.0 FP8
# using --moe-a2a-backend ascend_ops + optional env-gated activation capture.
set -eo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SGLANG_SOURCE_ROOT=${SGLANG_SOURCE_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}
MODEL_PATH=${MODEL_PATH:-/mnt/share/weight/LongCat-2.0-FP8}
CANN_ENV=${CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}
ATB_ENV=${ATB_ENV:-/usr/local/Ascend/nnal/atb/set_env.sh}

NUM_LAYERS=${NUM_LAYERS:-8}
HTTP_PORT=${HTTP_PORT:-10086}
GRAPH_MODE=${GRAPH_MODE:-eager}        # eager (captures all submodules) | graph (ACLGraph parity)
ENABLE_NEXTN=${ENABLE_NEXTN:-1}        # 1 (NEXTN + TARGET_VERIFY + MC2 copy experts) | 0
OUT_ROOT=${OUT_ROOT:-/mnt/share/hanwlax/workspace/progress/longcat2_0/cpu_verify}
CAPTURE_DIR=${CAPTURE_DIR:-${OUT_ROOT}/capture_${NUM_LAYERS}layer}
CAPTURE_MIN_SEQ_LEN=${CAPTURE_MIN_SEQ_LEN:-7000}
CAPTURE_MAX_STEPS=${CAPTURE_MAX_STEPS:-8}
CAPTURE_TAIL_TOKENS=${CAPTURE_TAIL_TOKENS:-4}

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY PYTHONPATH
# shellcheck source=/dev/null
[[ -f "$CANN_ENV" ]] && source "$CANN_ENV"
# shellcheck source=/dev/null
[[ -f "$ATB_ENV" ]] && source "$ATB_ENV"

export PYTHONPATH="${SGLANG_SOURCE_ROOT}/python${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export TORCH_NPU_DEVICE_CAPABILITY=${TORCH_NPU_DEVICE_CAPABILITY:-8.0}
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-3000}
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-200}
export DEEPEP_HCCL_BUFFSIZE=${DEEPEP_HCCL_BUFFSIZE:-2000}
export HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-AIV}
export STREAMS_PER_DEVICE=${STREAMS_PER_DEVICE:-32}
export SGLANG_SET_CPU_AFFINITY=${SGLANG_SET_CPU_AFFINITY:-1}
export SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=${SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS:-1}
export ASCEND_USE_FIA=${ASCEND_USE_FIA:-1}
export SGLANG_NPU_USE_MLAPO=${SGLANG_NPU_USE_MLAPO:-0}
export SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8=${SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8:-0}
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=${SGLANG_ENABLE_OVERLAP_PLAN_STREAM:-1}
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK:-8}
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}

if [[ "$GRAPH_MODE" == "eager" && -n "$CAPTURE_DIR" ]]; then
    mkdir -p "$CAPTURE_DIR"
    export SGLANG_LONGCAT_CPU_VERIFY_DIR="$CAPTURE_DIR"
    export SGLANG_LONGCAT_CPU_VERIFY_MIN_SEQ_LEN="$CAPTURE_MIN_SEQ_LEN"
    export SGLANG_LONGCAT_CPU_VERIFY_MAX_STEPS="$CAPTURE_MAX_STEPS"
    export SGLANG_LONGCAT_CPU_VERIFY_TAIL_TOKENS="$CAPTURE_TAIL_TOKENS"
else
    unset SGLANG_LONGCAT_CPU_VERIFY_DIR
fi

EXTRA_ARGS=()
if [[ "$GRAPH_MODE" == "eager" ]]; then
    EXTRA_ARGS+=(--disable-cuda-graph)
else
    EXTRA_ARGS+=(--cuda-graph-bs-decode 4 8)
fi

if [[ "$ENABLE_NEXTN" == "1" ]]; then
    EXTRA_ARGS+=(
        --speculative-algorithm NEXTN
        --speculative-draft-model-path "$MODEL_PATH"
        --speculative-draft-model-quantization fp8
        --speculative-draft-kv-cache-dtype bf16
        --speculative-eagle-topk 1
        --speculative-num-steps 3
        --speculative-num-draft-tokens 4
    )
fi

OVERRIDE_JSON="{\"num_layers\": ${NUM_LAYERS}, \"num_hidden_layers\": ${NUM_LAYERS}}"

printf '[LongCat-2.0 1-node CPU-verify] layers=%s graph=%s nextn=%s requant=%s capture_dir=%s\n' \
    "$NUM_LAYERS" "$GRAPH_MODE" "$ENABLE_NEXTN" "$SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8" "${SGLANG_LONGCAT_CPU_VERIFY_DIR:-<off>}"

exec python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --tokenizer-path "$MODEL_PATH" \
    --served-model-name LongCat-2.0 \
    --trust-remote-code \
    --model-loader-extra-config '{"enable_multithread_load": true}' \
    --json-model-override-args "$OVERRIDE_JSON" \
    --device npu \
    --attention-backend ascend \
    --quantization fp8 \
    --dtype bfloat16 \
    --kv-cache-dtype bf16 \
    --tp-size 8 \
    --ep-size 8 \
    --attn-dp-size 1 \
    --moe-a2a-backend ascend_ops \
    --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency"}' \
    --page-size 128 \
    --mem-fraction-static 0.88 \
    --max-total-tokens 32768 \
    --context-length 262144 \
    --chunked-prefill-size 1024 \
    --max-running-requests 2 \
    --disable-radix-cache \
    --watchdog-timeout 9000 \
    --host 0.0.0.0 \
    --port "$HTTP_PORT" \
    "${EXTRA_ARGS[@]}"
