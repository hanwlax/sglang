# DeepSeek V4.1 Flash 1214 on two Atlas A2 hosts

Experimental text-only bring-up for two hosts with eight 910B devices each.
Start with a local ModelSlim W4A8 export, CANN 9.2.0 and matching driver,
PyTorch, torch_npu, Triton, HCCL, SGLang and DeepEP dependencies on both
hosts. Check host RAM for Engram, free device memory, RDMA connectivity and
the actual weight revision. Capacity and accuracy require hardware tests.

## Build and verify

Use the paired sgl-kernel-npu branch (base d9f058973dae, patch c25dd00e).
Follow its docs/build.md A2 instructions. Use the repository-root setup.py
with `--arch-version 2201 --third-party-soc ascend910b` and all profiles.
Build DeepEP separately with `bash build.sh -a deepep 910B`.
The third-party build needs access to the pinned source repositories.
The legacy kernels target produces a different wheel.

Run the following at this SGLang checkout's root in a prepared Linux build
environment with setuptools-scm and wheel. The temporary copy keeps the
default project metadata intact. Use a build version from your checkout
if SCM metadata is unavailable in the copy.

```bash
set -eu
stage=$(mktemp -d)
cp -a python "$stage/"
cp "$stage/python/pyproject_npu.toml" "$stage/python/pyproject.toml"
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG="0.0.0+g$(git rev-parse --short HEAD)"
SGLANG_BUILD_RUST_EXTS=none python3 -m pip wheel --no-index --no-deps \
  --no-build-isolation -w "$stage/dist" "$stage/python"
ls "$stage/dist"
PYTHONPATH="$PWD/python" python3 -m pytest -q \
  test/registered/moe/test_hash_topk.py \
  test/registered/unit/layers/quantization/test_modelslim_mapping.py \
  -k 'npu_hash_topk or sidecar_maps or split_int8'
```

Set `MODEL` to the local checkpoint directory and `KERNEL_WHEEL` to the
exact kernel wheel. Use the same artifacts and environment on both hosts.
The offline check reads the archive and JSON metadata only. It cannot
verify the model revision, shard contents, loaded libraries or device ABI.

```bash
python3 test/manual/ascend/dsv41_a2/preflight.py "$KERNEL_WHEEL" "$MODEL" --attn-dp 2
```

If the export has INT8 Engram tables and host mapping is needed, repeat the
check with `--host-uva` and append
`--engram-config '{"placement":"cpu","host_uva":true}'` to the launch.
Confirm that the storage shapes, scale dtype and host registration limits
match. Leave UVA off for other table formats.

## Two-host eager smoke test

Use the built wheels in the target environment. Check the module paths with
`python3 -c 'import sglang, sgl_kernel_npu, deep_ep; print(sglang.__file__, sgl_kernel_npu.__file__, deep_ep.__file__)'`.
Run the kernel operator tests before the full model. On each host check
availability and health for every allocated device, for example
`timeout 60 npu-smi info -i 0 -t health`. Stop on unavailable or unhealthy
devices. Set `ASCEND_RT_VISIBLE_DEVICES` to the eight allocated healthy
devices, `DIST_ADDR` to rank 0's reachable IP and free port (host:port),
`NODE_RANK` to 0 or 1 and `IFACE` to the local inter-host interface.
Use the same TP/EP and attention DP values on both hosts.

```bash
export HCCL_SOCKET_IFNAME="${IFACE:?}" GLOO_SOCKET_IFNAME="$IFACE"
export SGLANG_OPT_USE_TILELANG_MHC_PRE=0 SGLANG_OPT_USE_TILELANG_MHC_POST=0
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=0 SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
python3 -m sglang.launch_server \
  --model-path "${MODEL:?}" --served-model-name dsv41 --language-model-only \
  --device npu --attention-backend dsv4 --quantization modelslim \
  --page-size 128 --kv-cache-dtype bfloat16 --context-length 8192 \
  --nnodes 2 --node-rank "${NODE_RANK:?}" --dist-init-addr "${DIST_ADDR:?}" \
  --tp-size 16 --ep-size 16 --attn-dp-size 2 --enable-dp-lm-head \
  --moe-a2a-backend deepep --deepep-mode auto \
  --disable-decode-cuda-graph --disable-prefill-cuda-graph --disable-radix-cache \
  --chunked-prefill-size 4096 --max-running-requests 16 --mem-fraction-static 0.80 \
  --host 127.0.0.1 --port 8001
```

Attention DP2 implies attention TP8. If query heads or output groups do not
divide evenly, repeat the preflight with `--attn-dp 16` and change
`--attn-dp-size` to 16 on both hosts for attention TP1. Check memory again.
The example assumes the native V4.1 configuration is recognized. Inspect
the resolved architecture (DeepseekV4ForCausalLM), low ratios, ModelSlim
schemes and kernel paths before making any config overrides.

On rank 0 after warm-up, send one local request.

```bash
curl -fsS http://127.0.0.1:8001/generate -H 'Content-Type: application/json' \
  -d '{"text":"What is 123 times 456?","sampling_params":{"temperature":0,"max_new_tokens":256}}'
```

Verify prefill and decode, finite scores, absence of loops and the answer
56088. Compare deterministic prompts and accuracy with a trusted baseline
before enabling graphs, Radix, longer contexts or speculation one at a time.
On a device exception such as 507035, stop retrying and retain the rank,
device, operator, PID and logs for diagnosis.
