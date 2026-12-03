#!/usr/bin/env bash
# Single-node 8-card Ascend 950DT launcher for 8-layer cut LongCat-2.0 FP8
# using --moe-a2a-backend ascend_ops + env-gated CPU-reference activation capture.
# Aligned with the working single-node LongCat-2.0-FP8-cut runtime & HCCL config.
set -eo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SGLANG_SOURCE_ROOT=${SGLANG_SOURCE_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}
MODEL_PATH=${MODEL_PATH:-/mnt/share/hanwlax/weights/LongCat-2.0-FP8-cut}
CANN_ENV=${CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}
ATB_ENV=${ATB_ENV:-/usr/local/Ascend/nnal/atb/set_env.sh}

# Optional: set OVERRIDE_NUM_LAYERS=8 only if pointing MODEL_PATH at the full 38-layer checkpoint.
OVERRIDE_NUM_LAYERS=${OVERRIDE_NUM_LAYERS:-}
HTTP_PORT=${HTTP_PORT:-10086}
GRAPH_MODE=${GRAPH_MODE:-eager}        # eager (captures all submodules) | graph (ACLGraph parity)
ENABLE_NEXTN=${ENABLE_NEXTN:-0}        # 0 (plain decode, still runs MC2 copy experts) | 1 (NEXTN)
ATTN_DP_SIZE=${ATTN_DP_SIZE:-1}        # 1 | 2 (test idle-DP / DP-attention path)
MOE_A2A_BACKEND=${MOE_A2A_BACKEND:-ascend_ops}  # ascend_ops | deepep
DEEPEP_MODE=${DEEPEP_MODE:-auto}
CUDA_GRAPH_BS_DECODE=${CUDA_GRAPH_BS_DECODE:-"4 8 16"}
MAX_RUNNING_REQUESTS=${MAX_RUNNING_REQUESTS:-16}
if [[ -z "${MEM_FRACTION_STATIC:-}" ]]; then
    if (( ATTN_DP_SIZE > 1 )); then
        MEM_FRACTION_STATIC=0.90
    else
        MEM_FRACTION_STATIC=0.85
    fi
fi
OUT_ROOT=${OUT_ROOT:-/mnt/share/hanwlax/workspace/progress/longcat2_0/cpu_verify}
CAPTURE_DIR=${CAPTURE_DIR:-${OUT_ROOT}/capture_8layer}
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

export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK:-32}
export MOE_ENABLE_TOPK_NEG_ONE=${MOE_ENABLE_TOPK_NEG_ONE:-1}
export DEEPEP_HYBRID_DEPLOYMENT=${DEEPEP_HYBRID_DEPLOYMENT:-1}
export TORCH_NPU_DEVICE_CAPABILITY=${TORCH_NPU_DEVICE_CAPABILITY:-8.0}
export HCCL_SOCKET_IFNAME=${HCCL_SOCKET_IFNAME:-enp35s0f2}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-data0.3001}
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-3000}
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-200}
export DEEPEP_HCCL_BUFFSIZE=${DEEPEP_HCCL_BUFFSIZE:-1536}
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}
export SGLANG_SET_CPU_AFFINITY=${SGLANG_SET_CPU_AFFINITY:-1}
export SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=${SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS:-1}
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=${SGLANG_ENABLE_OVERLAP_PLAN_STREAM:-1}
export STREAMS_PER_DEVICE=${STREAMS_PER_DEVICE:-32}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/root/.cache/sglang/triton}
export HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-AIV}
unset ASCEND_LAUNCH_BLOCKING

export ASCEND_USE_FIA=${ASCEND_USE_FIA:-1}
export SGLANG_NPU_USE_MLAPO=${SGLANG_NPU_USE_MLAPO:-0}
export SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8=${SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8:-0}

mkdir -p "$OUT_ROOT"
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
if [[ -n "$OVERRIDE_NUM_LAYERS" ]]; then
    EXTRA_ARGS+=(--json-model-override-args "{\"num_layers\": ${OVERRIDE_NUM_LAYERS}, \"num_hidden_layers\": ${OVERRIDE_NUM_LAYERS}}")
fi

if [[ "$GRAPH_MODE" == "eager" ]]; then
    EXTRA_ARGS+=(--disable-cuda-graph)
else
    read -r -a _CG_BS <<< "$CUDA_GRAPH_BS_DECODE"
    EXTRA_ARGS+=(--cuda-graph-bs-decode "${_CG_BS[@]}")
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

if [[ "$MOE_A2A_BACKEND" == "ascend_ops" ]]; then
    EXTRA_ARGS+=(--moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency"}')
elif [[ "$MOE_A2A_BACKEND" == "deepep" ]]; then
    EXTRA_ARGS+=(--deepep-mode "$DEEPEP_MODE")
fi

LOG_FILE="${OUT_ROOT}/serve_8layer_${GRAPH_MODE}_dp${ATTN_DP_SIZE}_${MOE_A2A_BACKEND}_$(date +%Y%m%d%H%M%S).log"

printf '[LongCat-2.0 1-node CPU-verify] model=%s graph=%s nextn=%s dp=%s a2a=%s requant=%s capture_dir=%s log=%s\n' \
    "$MODEL_PATH" "$GRAPH_MODE" "$ENABLE_NEXTN" "$ATTN_DP_SIZE" "$MOE_A2A_BACKEND" "$SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8" \
    "${SGLANG_LONGCAT_CPU_VERIFY_DIR:-<off>}" "$LOG_FILE"

python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --tokenizer-path "$MODEL_PATH" \
    --served-model-name LongCat-2.0 \
    --trust-remote-code \
    --quantization fp8 \
    --model-loader-extra-config '{"enable_multithread_load": true}' \
    --device npu \
    --attention-backend ascend \
    --dtype bfloat16 \
    --kv-cache-dtype bf16 \
    --tp-size 8 \
    --attn-dp-size "$ATTN_DP_SIZE" \
    --enable-dp-lm-head \
    --ep-size 8 \
    --moe-a2a-backend "$MOE_A2A_BACKEND" \
    --disaggregation-mode null \
    --page-size 128 \
    --mem-fraction-static "$MEM_FRACTION_STATIC" \
    --chunked-prefill-size 4096 \
    --max-running-requests "$MAX_RUNNING_REQUESTS" \
    --disable-radix-cache \
    --watchdog-timeout 9000 \
    --host 0.0.0.0 \
    --port "$HTTP_PORT" \
    "${EXTRA_ARGS[@]}" \
    2>&1 | tee "$LOG_FILE"
