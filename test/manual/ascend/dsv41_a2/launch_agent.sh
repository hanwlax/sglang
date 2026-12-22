#!/usr/bin/env bash
# Run on both hosts after the source, native wheels and network setup in README.md.
set -eo pipefail
cd "${SGLANG_SRC:?Set SGLANG_SRC to the SGLang checkout}"
export PYTHONPATH="$SGLANG_SRC/python${PYTHONPATH:+:$PYTHONPATH}"
export HCCL_SOCKET_IFNAME="${IFACE:?}" GLOO_SOCKET_IFNAME="$IFACE"
export SGLANG_OPT_USE_TILELANG_MHC_PRE=0 SGLANG_OPT_USE_TILELANG_MHC_POST=0
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=0 SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
: "${MODEL:?}" "${DIST_ADDR:?}" "${NODE_RANK:?}" "${ASCEND_RT_VISIBLE_DEVICES:?}"
stage=${1:-radix}
case "$stage" in
  eager) flags=(--disable-radix-cache --disable-decode-cuda-graph) ;;
  radix) flags=(--disable-decode-cuda-graph) ;;
  graph|dspark) flags=(--cuda-graph-bs-decode 1 2 4 8) ;;
  *) echo "usage: bash launch_agent.sh [eager|radix|graph|dspark]" >&2; exit 2 ;;
esac

if [[ "$stage" == dspark ]]; then
  export SGLANG_RAGGED_VERIFY_MODE=static
  export SGLANG_DSPARK_NVLINK_VOCAB_GATHER=0
  flags+=(
    --speculative-algorithm DSPARK
    --speculative-draft-model-path "$MODEL"
    --speculative-draft-model-quantization modelslim
    --speculative-draft-attention-backend ascend
    --speculative-num-draft-tokens 6
    --speculative-dspark-block-size 5
  )
fi
if [[ ${HOST_UVA:-0} == 1 ]]; then
  flags+=(--engram-config '{"placement":"cpu","host_uva":true}')
fi

python3 -m sglang.launch_server \
  --model-path "$MODEL" --served-model-name dsv41 --language-model-only \
  --device npu --attention-backend dsv4 --quantization modelslim \
  --page-size 128 --kv-cache-dtype bfloat16 --context-length "${CONTEXT_LENGTH:-8192}" \
  --nnodes 2 --node-rank "$NODE_RANK" --dist-init-addr "$DIST_ADDR" \
  --tp-size 16 --ep-size 16 --attn-dp-size "${ATTN_DP:-2}" --enable-dp-lm-head \
  --moe-a2a-backend deepep --deepep-mode auto --disable-prefill-cuda-graph \
  --chunked-prefill-size 4096 --max-running-requests 16 --mem-fraction-static 0.80 \
  --reasoning-parser deepseek-v41 --tool-call-parser deepseekv41 \
  --enable-cache-report --enable-metrics --host 127.0.0.1 --port 8001 \
  "${flags[@]}" 2>&1 | tee "${ROOT:-$HOME}/agent-$stage-rank$NODE_RANK-$(date +%Y%m%d-%H%M%S).log"
