# DeepSeek V4.1 Flash 1214 on two Atlas A2 hosts

The target is a streaming coding agent on two hosts with eight 910B devices
each. Steps 1–3 isolate startup issues. Continue to step 4 for the actual
agent workload, including prefix reuse and tool-result turns.
Run **SGLang directly from the checkout via PYTHONPATH** on both hosts.
Only the native kernel and DeepEP packages require a build. Use matching
Linux images with CANN 9.2.0, compatible drivers, Python, PyTorch, torch_npu,
Triton, HCCL and the SGLang NPU dependencies already available. Check RDMA,
free device memory, host RAM and the actual ModelSlim W4A8 weight revision.
The two-host topology, capacity and accuracy require hardware validation.

## 1. Build once on a matching A2 build host

Use a fresh checkout. DeepEP recreates the repository's build directory, so
build it first. This example uses the full 2201 kernel wheel with all CANN
9.2.0 profiles. The 2201 third-party default targets A3. Specify
`--third-party-soc ascend910b` for A2. The legacy kernels target produces a
different package. The submodules and pinned third-party sources need GitCode
access. See the [paired kernel guide](https://github.com/hanwlax/sgl-kernel-npu/blob/c25dd00e3f8e3578803bf64a0c3365c875cbc599/docs/build.md).

```bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
ROOT="$HOME/dsv41-a2"
mkdir -p "$ROOT"
git clone --depth 1 --branch codex/dsv41-1214-a2 --single-branch \
  https://github.com/hanwlax/sgl-kernel-npu.git "$ROOT/sgl-kernel-npu"
cd "$ROOT/sgl-kernel-npu"
git submodule update --init --recursive
pip3 show wheel >/dev/null
python3 -c 'import torch, torch_npu, setuptools, wheel; print(torch.__version__, torch_npu.__version__)'
python3 tests/python/sgl_kernel_npu/test_third_party_soc.py
python3 setup.py --arch-version 2201 --third-party-soc ascend910b \
  --plan --cann-version 9.2.0
bash build.sh -a deepep 910B
python3 setup.py --arch-version 2201 --third-party-soc ascend910b -j 8
cd output
sha256sum sgl_kernel_npu-*.whl deep_ep-*.whl > SHA256SUMS
cat SHA256SUMS
```

The plan previews the named release. The build uses the active SDK.
Make the two wheels and SHA256SUMS available in the same output directory
on both hosts. Use an approved transfer route or shared storage. If you
already have a compatible A2 DeepEP, you can omit its build, checksum entry,
extraction and symlink, and check its existing import path instead.

## 2. Load the SGLang source on each host

Run the following in Bash on both nodes. Use the same SGLang commit and
model revision. Adjust the toolkit and checkpoint paths. The unpacked wheels
live in a fresh directory, leaving the image's packages untouched. DeepEP
imports deep_ep_cpp as a top-level module, hence the local symlink.

```bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
ROOT="$HOME/dsv41-a2"
mkdir -p "$ROOT"
git clone --depth 1 --branch codex/dsv41-1214-a2 --single-branch \
  https://github.com/hanwlax/sglang.git "$ROOT/sglang"
export SGLANG_SRC="$ROOT/sglang"
git -C "$SGLANG_SRC" rev-parse HEAD
export MODEL=/models/DeepSeek-V4.1-Flash-1214-W4A8
export ATTN_DP=2
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
cd "$ROOT/sgl-kernel-npu/output"
sha256sum -c SHA256SUMS
python3 "$SGLANG_SRC/test/manual/ascend/dsv41_a2/preflight.py" \
  sgl_kernel_npu-*.whl "$MODEL" --attn-dp "$ATTN_DP"
NATIVE_DIR=$(mktemp -d "$ROOT/native.XXXXXXXX")
export NATIVE_DIR
python3 -m zipfile -e sgl_kernel_npu-*.whl "$NATIVE_DIR"
python3 -m zipfile -e deep_ep-*.whl "$NATIVE_DIR"
ln -s "$NATIVE_DIR"/deep_ep/deep_ep_cpp*.so "$NATIVE_DIR/"
export PYTHONPATH="$SGLANG_SRC/python:$NATIVE_DIR${PYTHONPATH:+:$PYTHONPATH}"
cd "$SGLANG_SRC"
```

The preflight reads the wheel and checkpoint JSON. It cannot validate shard
contents, ABI or device execution. For INT8 Engram host mapping, add
`--host-uva` to the preflight and append
`--engram-config '{"placement":"cpu","host_uva":true}'` to the launch.
Confirm storage shapes, scale dtype and host registration limits first.
Keep UVA off for other formats.

Check allocation and health before importing the native libraries. Replace
0 through 7 if your assigned device IDs differ. Stop on busy, unhealthy or
unavailable devices. Run the operator tests from the kernel guide before
launching the model.

```bash
for id in ${ASCEND_RT_VISIBLE_DEVICES//,/ }; do
  timeout 60 npu-smi info -i "$id" -t health
done
python3 - <<'PY'
import os
from pathlib import Path
import sglang, sgl_kernel_npu, deep_ep, deep_ep_cpp
src = Path(os.environ["SGLANG_SRC"]).resolve() / "python"
native = Path(os.environ["NATIVE_DIR"]).resolve()
for module in (sglang, sgl_kernel_npu, deep_ep, deep_ep_cpp):
    path = Path(module.__file__).resolve()
    print(module.__name__, path)
    assert path.is_relative_to(src if module is sglang else native)
PY
python3 -m sglang.launch_server --help >/dev/null
```

If pytest and the test dependencies are available, also run the regression
tests from the SGLang root.

```bash
python3 -m pytest -q test/registered/moe/test_hash_topk.py \
  test/registered/unit/layers/quantization/test_modelslim_mapping.py \
  -k 'npu_hash_topk or sidecar_maps or split_int8'
```

## 3. Launch in the same two shells

Set `NODE_RANK=0` on the first host and `NODE_RANK=1` on the second.
Both hosts must use the same reachable rank 0 IP and free rendezvous port.
Replace the example interface with each host's inter-host interface.

```bash
# Example on node 0
export NODE_RANK=0 DIST_ADDR=192.0.2.10:29500 IFACE=bond0
```

```bash
# Example on node 1
export NODE_RANK=1 DIST_ADDR=192.0.2.10:29500 IFACE=bond0
```

Run the same command on both hosts. This starts TP16, EP16, attention DP2
and attention TP8. If the query heads or output groups do not divide evenly,
set `ATTN_DP=16` on both hosts and repeat the preflight for attention TP1.
Check memory again. Keep graphs, Radix and speculation off for this test.

```bash
export HCCL_SOCKET_IFNAME="${IFACE:?}" GLOO_SOCKET_IFNAME="$IFACE"
export SGLANG_OPT_USE_TILELANG_MHC_PRE=0 SGLANG_OPT_USE_TILELANG_MHC_POST=0
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=0 SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
python3 -m sglang.launch_server \
  --model-path "${MODEL:?}" --served-model-name dsv41 --language-model-only \
  --device npu --attention-backend dsv4 --quantization modelslim \
  --page-size 128 --kv-cache-dtype bfloat16 --context-length 8192 \
  --nnodes 2 --node-rank "${NODE_RANK:?}" --dist-init-addr "${DIST_ADDR:?}" \
  --tp-size 16 --ep-size 16 --attn-dp-size "${ATTN_DP:?}" --enable-dp-lm-head \
  --moe-a2a-backend deepep --deepep-mode auto \
  --disable-decode-cuda-graph --disable-prefill-cuda-graph --disable-radix-cache \
  --chunked-prefill-size 4096 --max-running-requests 16 --mem-fraction-static 0.80 \
  --host 127.0.0.1 --port 8001 2>&1 | tee "$ROOT/launch-rank$NODE_RANK-$(date +%Y%m%d-%H%M%S).log"
```

Inspect the resolved architecture (DeepseekV4ForCausalLM), compression ratios,
ModelSlim schemes and loaded kernel paths. The HTTP listener is local to
rank 0. After warm-up, send a request from another shell on rank 0.

```bash
curl -fsS http://127.0.0.1:8001/generate -H 'Content-Type: application/json' \
  -d '{"text":"What is 123 times 456?","sampling_params":{"temperature":0,"max_new_tokens":256}}'
```

Check prefill and decode, finite scores, absence of loops and the answer
56088. Compare deterministic prompts and accuracy with a trusted baseline
before enabling graphs, Radix, longer contexts or speculation one at a time.
On a device exception such as 507035, stop retrying and retain the rank,
device, operator, PID and logs for diagnosis.

## 4. Validate the agent workload

Use the same source, native packages, device allocation, model and network
variables as above. The [launcher](launch_agent.sh) adds the V4.1 reasoning
and tool-call parsers, cache usage reporting and metrics. Choose one stage
per run on both hosts. Stop the previous service normally before switching
stages. Each restart loses cached prefixes. Keep both requests of a trial
on one running server.

| Stage | Radix | Decode graph | DSpark | What to compare |
| --- | --- | --- | --- | --- |
| eager | off | off | off | Correct tool calls and follow-up output without reuse |
| radix | on | off | off | Cached prompt tokens and time to first streamed output on follow-up |
| graph | on | BS 1, 2, 4, 8 | off | Actual decode replay, output correctness, per-token latency and free cache capacity |
| dspark | on | BS 1, 2, 4, 8 | static | Draft acceptance, tool correctness and end-to-end time versus graph |

Leave prefill graphs disabled. The V4.1 low-ratio C1/C2 path on arch22
returns false in `_supports_dsv4_prefill_graph_capture`. Verify decode graph
capture **and replay** in runtime logs or a trace. DSpark uses the same
checkpoint for draft weights and requires compatible draft tensors. The
settings of six draft tokens and block size five are a starting point
adapted from the A3 recipe. No A2 performance or compatibility is implied.

```bash
cd "$SGLANG_SRC"
# Both hosts, with the corresponding NODE_RANK in each shell
export CONTEXT_LENGTH=8192
bash test/manual/ascend/dsv41_a2/launch_agent.sh radix
```

Use `HOST_UVA=1` only after the host-UVA preflight. Try `graph` after
`radix`, then `dspark` after `graph`. Increase CONTEXT_LENGTH separately to
32768, 65536 and 131072 as the checkpoint and measured memory budget permit.
Test actual long histories at each size. A larger configured limit alone
does not test long-context behavior.

### Run a streaming tool round trip on rank 0

In another shell in the SGLang checkout, run the standard-library probe.
The client sends the same tool schema and stable history, reassembles streamed
tool arguments and returns a fresh synthetic build ID using the tool call ID.
It checks that the final answer contains exactly that ID. No real tool runs.

```bash
cd "$HOME/dsv41-a2/sglang"
python3 test/manual/ascend/dsv41_a2/agent_probe.py --rank 0
python3 test/manual/ascend/dsv41_a2/agent_probe.py --rank 1
curl -fsS http://127.0.0.1:8001/metrics | grep -E 'spec_accept|cache_hit|time_to_first_token'
```

For the eager control only, pass `--allow-miss`. Each invocation creates a
fresh trial. `--lines` increases the repeated project notes. Read the actual
prompt token count and leave room for both replies. The first-delta timer
includes reasoning or tool fragments. It measures client-visible streaming
latency and can differ from server TTFT. At least one cached 128-token page
on the second request is a minimal smoke check. For a long, stable prefix
expect reuse to grow with its length. Investigate low reuse, evictions,
changed templates and unexpected routing even if the smoke check passes.

For attention DP2, route a session consistently with the HTTP header
`X-Data-Parallel-Rank: 0` or `1`. These are logical DP ranks. Spread different
sessions across the available ranks. Preserve the system prompt, tool order,
message serialization and prior tool call IDs. Keep timestamps and changing
state out of the shared prefix. If the agent cannot set this header, implement
session affinity in its gateway and verify cache hits on the real client.

Before choosing a deployment, replay representative multi-turn agent traces
including long tool output, streaming, back-to-back calls, concurrent sessions
and recovery after eviction. Compare task success, malformed or repeated calls,
cached tokens relative to the reusable prefix, p50/p95 follow-up TTFT, TPOT,
full task latency and memory pressure. Keep DSpark only if correct tool
behavior and task latency hold up against the graph-only baseline. The local
probe does not establish those production results.
