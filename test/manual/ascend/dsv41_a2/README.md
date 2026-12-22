# DeepSeek V4.1 Flash 1214 on two Atlas A2 hosts

Experimental text-only smoke test for two hosts with eight 910B devices each.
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
