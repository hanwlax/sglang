#!/usr/bin/env bash
# Inside the existing hanwlax-longcat2.0 container.
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
base=$PWD
TOPOLOGY=${TOPOLOGY:-dual}
ENABLE_NEXTN=${ENABLE_NEXTN:-0}
NUM_LAYERS=${NUM_LAYERS:-2}
HTTP_P=${HTTP_P:-10181}
HTTP_D=${HTTP_D:-10182}
ROUTER_PORT=${ROUTER_PORT:-10180}
BOOTSTRAP_PORT=${BOOTSTRAP_PORT:-18998}
[[ $# -eq 0 || ( $# -eq 1 && "$1" == --dry-run ) ]] || exit 2
dry=${1:-}
local_ips=$(hostname -I)
NODE_IP=
for candidate in 192.168.25.209 192.168.25.212 192.168.25.216 192.168.25.217; do
    if [[ " $local_ips " == *" $candidate "* ]]; then NODE_IP=$candidate; break; fi
done
[[ -n "$NODE_IP" ]] || { echo "Cannot identify blue-zone host IP" >&2; exit 1; }
P_IP=192.168.25.212
D_IP=192.168.25.216
case "$TOPOLOGY" in
    single) P_IP=$NODE_IP; D_IP=$NODE_IP; TP=8; roles=(prefill decode router) ;;
    dual)
        [[ "$NODE_IP" == "$P_IP" || "$NODE_IP" == "$D_IP" ]] || {
            echo "Dual topology uses 192.168.25.212 (P) and 192.168.25.216 (D)" >&2
            exit 2
        }
        TP=16
        if [[ "$NODE_IP" == "$P_IP" ]]; then roles=(prefill router); else roles=(decode); fi ;;
    *) echo "TOPOLOGY must be single or dual" >&2; exit 2 ;;
esac
[[ "$ENABLE_NEXTN" == 0 || "$ENABLE_NEXTN" == 1 ]] || exit 2
python3 "$base/prepare_pd.py" --layers "$NUM_LAYERS" \
    --source "${SGLANG_SOURCE_ROOT:-/home/hanwlax/workspace/sglang}" \
    --model "${MODEL_SOURCE:-/home/l00951279/longcat2/LongCat-2.0-INT8-part}"
MODEL_PATH="$base/model_cut$NUM_LAYERS"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY PYTHONPATH
source /usr/local/Ascend/ascend-toolkit/set_env.sh
if [[ -f /usr/local/Ascend/nnal/atb/set_env.sh ]]; then source /usr/local/Ascend/nnal/atb/set_env.sh; fi
export PYTHONPATH="$base/runtime_pd/python${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export HCCL_SOCKET_IFNAME=${HCCL_SOCKET_IFNAME:-enp196s0f0}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$HCCL_SOCKET_IFNAME}
export HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-AI_CPU}
export HCCL_CONNECT_TIMEOUT=3000
export HCCL_BUFFSIZE=200
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_SET_CPU_AFFINITY=1
export SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0
export SGLANG_ENABLE_DELAY_SAMPLE=0
export SGLANG_DEBUG_LONGCAT_ACTIVATIONS=0
export SGLANG_NPU_USE_MLAPO=0
export ASCEND_USE_FIA=1
export ASCEND_MF_STORE_URL="${ASCEND_MF_STORE_URL:-tcp://$P_IP:24670}"
export ASCEND_MF_TRANSFER_PROTOCOL=${ASCEND_MF_TRANSFER_PROTOCOL:-sdma}
unset ASCEND_LAUNCH_BLOCKING
python3 - <<'PY'
import importlib.util
from pathlib import Path
import os
assert importlib.util.find_spec("memfabric_hybrid"), "Ascend PD requires memfabric_hybrid in this container"
assert Path("/sys/class/net", os.environ["HCCL_SOCKET_IFNAME"]).exists(), "Missing HCCL interface"
PY
log_dir="$base/logs/pd_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$log_dir"
common=(--model-path "$MODEL_PATH" --tokenizer-path "$MODEL_PATH"
    --served-model-name LongCat-2.0 --trust-remote-code
    --model-loader-extra-config '{"enable_multithread_load":false}'
    --device npu --attention-backend ascend --quantization compressed-tensors
    --dtype bfloat16 --kv-cache-dtype bf16
    --nnodes 1 --node-rank 0 --tp-size "$TP" --pp-size 1
    --dp-size 1 --attn-dp-size 1 --ep-size 1 --moe-a2a-backend none
    --disaggregation-transfer-backend ascend --disaggregation-bootstrap-port "$BOOTSTRAP_PORT"
    --page-size 128 --mem-fraction-static "${MEM_FRACTION_STATIC:-0.85}"
    --context-length 2048 --max-total-tokens 4096 --chunked-prefill-size 512
    --max-running-requests 2 --watchdog-timeout 9000
    --disable-radix-cache --disable-overlap-schedule
    --cuda-graph-backend-prefill disabled --cuda-graph-backend-decode disabled
    --host 0.0.0.0)
spec=()
if [[ "$ENABLE_NEXTN" == 1 ]]; then
    spec=(--speculative-algorithm NEXTN --speculative-draft-model-path "$MODEL_PATH"
          --speculative-draft-model-quantization compressed-tensors
          --speculative-draft-kv-cache-dtype bf16 --speculative-eagle-topk 1
          --speculative-num-steps 3 --speculative-num-draft-tokens 4)
fi
if [[ "$dry" != --dry-run ]]; then
    python3 - "$NODE_IP" "$P_IP" "$D_IP" "$HTTP_P" "$HTTP_D" "$ROUTER_PORT" "$BOOTSTRAP_PORT" <<'PY'
import socket
import sys
node, prefill, decode = sys.argv[1:4]
p_port, d_port, router_port, bootstrap_port = map(int, sys.argv[4:])
ports = []
if node == prefill:
    ports.extend((p_port, router_port, bootstrap_port))
if node == decode:
    ports.append(d_port)
sockets = []
try:
    for port in ports:
        sock = socket.socket()
        sockets.append(sock)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("0.0.0.0", port))
except OSError as error:
    raise SystemExit(f"Local service port {port} unavailable: {error}")
finally:
    for sock in sockets:
        sock.close()
PY
fi
# NEXTN configuration matches on both peers for PD auxiliary-state allocation.
pids=()
ready_pids=()
cleanup() {
    trap - EXIT INT TERM
    if (( ${#pids[@]} )); then
        kill "${pids[@]}" 2>/dev/null || true
        wait "${pids[@]}" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'host=%s topology=%s P=%s D=%s TP=%s layers=%s NEXTN=%s logs=%s\n' \
    "$NODE_IP" "$TOPOLOGY" "$P_IP" "$D_IP" "$TP" "$NUM_LAYERS" "$ENABLE_NEXTN" "$log_dir"
for role in "${roles[@]}"; do
    if [[ "$role" == router ]]; then
        command=(python3 -m sglang_router.launch_router --host 0.0.0.0 --port "$ROUTER_PORT"
            --pd-disaggregation --prefill "http://$P_IP:$HTTP_P" "$BOOTSTRAP_PORT"
            --decode "http://$D_IP:$HTTP_D" --policy round_robin
            --worker-startup-timeout-secs 9000)
    else
        gpu_base=0; port=$HTTP_P; dist_port=29581
        if [[ "$role" == decode ]]; then
            port=$HTTP_D; dist_port=29582
            if [[ "$TOPOLOGY" == single ]]; then gpu_base=8; fi
        fi
        command=(python3 -m sglang.launch_server "${common[@]}" "${spec[@]}"
            --disaggregation-mode "$role" --base-gpu-id "$gpu_base"
            --dist-init-addr "$NODE_IP:$dist_port" --port "$port")
    fi
    printf '%s COMMAND ' "$role"; printf '%q ' "${command[@]}"; printf '\n'
    if [[ "$dry" != --dry-run ]]; then
        if [[ "$role" == router ]]; then
            printf 'Waiting for Prefill and Decode health; logs %s\n' "$log_dir"
            python3 "$base/wait_pd_ready.py" --timeout 9000 \
                --url "http://$P_IP:$HTTP_P/health" \
                --url "http://$D_IP:$HTTP_D/health" "${ready_pids[@]}" || {
                echo "P/D readiness failed; inspect $log_dir/prefill.log and the D host decode.log" >&2
                exit 1
            }
        fi
        "${command[@]}" > "$log_dir/$role.log" 2>&1 &
        pids+=("$!")
        ready_pids+=(--pid "$!")
        printf 'Started %s PID=%s log=%s/%s.log\n' "$role" "$!" "$log_dir" "$role"
        if [[ "$role" == router ]]; then
            python3 "$base/wait_pd_ready.py" --timeout 9000 \
                --url "http://$P_IP:$ROUTER_PORT/health" "${ready_pids[@]}"
            printf 'Router ready http://%s:%s\n' "$P_IP" "$ROUTER_PORT"
        fi
    fi
done
if [[ "$dry" == --dry-run ]]; then exit 0; fi
printf 'Supervising local services; logs %s\n' "$log_dir"
set +e
wait -n "${pids[@]}"
status=$?
set -e
(( status != 0 )) || status=1
exit "$status"
