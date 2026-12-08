#!/usr/bin/env bash
# Run ./run.sh on both hosts of a pair, or TOPOLOGY=single ./run.sh on one host.
set -eo pipefail
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export TOPOLOGY=${TOPOLOGY:-dual}
export ENABLE_NEXTN=${ENABLE_NEXTN:-0}
export NUM_LAYERS=${NUM_LAYERS:-2}
if [[ -f /.dockerenv ]]; then exec bash "$base/run_pd.sh" "$@"; fi
container=${CONTAINER:-hanwlax-longcat2.0}
env_args=()
for name in TOPOLOGY ENABLE_NEXTN NUM_LAYERS SGLANG_SOURCE_ROOT MODEL_SOURCE \
    HTTP_P HTTP_D ROUTER_PORT BOOTSTRAP_PORT MEM_FRACTION_STATIC \
    HCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME HCCL_OP_EXPANSION_MODE ASCEND_MF_TRANSFER_PROTOCOL ASCEND_MF_STORE_URL; do
    if [[ -v "$name" ]]; then env_args+=(-e "$name=${!name}"); fi
done
docker_args=(-i)
if [[ -t 0 && -t 1 ]]; then docker_args+=(-t); fi
exec docker exec "${docker_args[@]}" "${env_args[@]}" -w "$base" "$container" bash ./run_pd.sh "$@"
