# LongCat-2.0 单机 64K / 1K Decode 性能准备

此方案保留 38 个 block，每个 block 的两段 Attention 和两段 dense MLP。
默认从每层保留前 16 个 routed experts，moe_topk 沿用原值 12，zero experts 设为 0。
Attention、Indexer、量化、RoPE、OE 和 dense MLP 的尺寸沿用原配置。
裁剪后权重用于性能实验，输出没有原模型的精度含义。

TP8 / attention DP8 / EP8 对应 attention TP1、MoE TP1，每卡一组完整 Attention，
每个 DP 同时四条请求，全机 32 条。dense MLP 仍沿用框架的 TP 路径。
此配置测量包含缩减后的 MoE 和通信，不能据此声称完整 768 专家模型达到同一 TPOT。
本轮默认关闭 NEXTN，保留 decode 图，按单步单 token 计时。

## 拉取工具

在绿区原容器内执行，客户端和服务端使用原本可用的 SGLang 环境。

```bash
cd /mnt/share/hanwlax/workspace/progress/longcat2_0
git clone --single-branch --branch longcat2.0-decode-perf \
  https://github.com/hanwlax/sglang.git longcat2-decode-perf-tools
git -C longcat2-decode-perf-tools pull --ff-only
T="$PWD/longcat2-decode-perf-tools/test/manual/ascend/longcat2_decode_perf"
```

## 生成裁剪模型和数据集

模型准备需要容器现有的 torch 和 safetensors。只含保留张量的 shard 使用软链，
需要剔除专家或裁 router 的 shard 重写到新目录，按一个 shard 控制 CPU 内存。
源模型目录必须继续可读。目标目录要求全新，准备完成后才可起服。
MTP 权重在此 NEXTN-off 配置中删除。

```bash
python3 "$T/prepare.py" model \
  --source /mnt/share/weight/LongCat-2.0-FP8 \
  --dest /mnt/share/weight/LongCat-2.0-FP8-perf-e16 \
  --experts 16

python3 "$T/prepare.py" dataset \
  --tokenizer /mnt/share/weight/LongCat-2.0-FP8 \
  --out d64k_o1k_b32
```

数据集通过本地 tokenizer 生成恰好 65536 个输入 token。requests.jsonl 包含
32 条原生 /generate 请求，input_ids 完全相同，每个 routed_dp_rank=0..7 各四条，
max_new_tokens=1024、ignore_eos=true。prefix.json 保存公共 token ID 序列，
manifest.json 保存长度、DP 分配和 SHA256。该数据为合成性能输入。
此 JSONL 由配套 run.py 读取。

## 单机启动

选择已获分配的 950DT 单机，在服务终端加载原容器 CANN/ATB 环境。
SGLANG_SOURCE_ROOT 指向当前验证过的框架 checkout，工具 checkout 只提供脚本。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export SGLANG_SOURCE_ROOT=/mnt/share/hanwlax/workspace/sglang
export PYTHONPATH="$SGLANG_SOURCE_ROOT/python"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_OP_EXPANSION_MODE=AI_CPU
export MOE_ENABLE_TOPK_NEG_ONE=1
export DEEPEP_HYBRID_DEPLOYMENT=1
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32
export SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=1
export SGLANG_SET_CPU_AFFINITY=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export TORCH_NPU_DEVICE_CAPABILITY=8.0
export SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8=0
export SGLANG_NPU_USE_MLAPO=0
export ASCEND_USE_FIA=1

python3 -m sglang.launch_server \
  --model-path /mnt/share/weight/LongCat-2.0-FP8-perf-e16 \
  --tokenizer-path /mnt/share/weight/LongCat-2.0-FP8 \
  --quantization fp8 --trust-remote-code \
  --served-model-name LongCat-2.0-perf \
  --device npu --attention-backend ascend --dtype bfloat16 --kv-cache-dtype bf16 \
  --nnodes 1 --node-rank 0 --tp-size 8 --attn-dp-size 8 --ep-size 8 \
  --enable-dp-lm-head \
  --moe-a2a-backend deepep --deepep-mode auto --deepep-dispatcher-output-dtype bf16 \
  --page-size 128 --mem-fraction-static 0.92 \
  --context-length 69632 --max-total-tokens 98304 \
  --max-running-requests 32 --chunked-prefill-size 8192 \
  --cuda-graph-bs-decode 1 2 4 --stream-interval 1 \
  --decode-log-interval 40 --watchdog-timeout 9000 \
  --host 0.0.0.0 --port 10086 2>&1 | tee serve_d64k.log
```

max_running_requests=32 在每个 attention DP worker 上分为 4。
chunked_prefill_size=8192 在解析后分为每 DP 1024。
max_total_tokens=98304 是每 worker 的上限。公共前缀被四个请求共享，
基本需求是 65536 + 4*1024 + 页尾余量；实际启动容量仍取决于显存 profile。
context_length=69632 包含 65536 输入、1024 输出及余量。

## 预热、压测与读取结果

在另一个客户端终端执行。

```bash
cd /mnt/share/hanwlax/workspace/progress/longcat2_0
T="$PWD/longcat2-decode-perf-tools/test/manual/ascend/longcat2_decode_perf"
out="d64k_result_$(date +%Y%m%d_%H%M%S)"
python3 "$T/run.py" --data d64k_o1k_b32 --out "$out"
cat "$out/summary.json"
```

run.py 保存服务和模型信息，检查 TP8/DP8/EP8、32 请求上限、NEXTN 关闭、radix 开启。
它先分别定向预热八个 DP，再逐 DP 探测缓存，最后同时发起 32 条请求。
每题 SSE、warmup.json、probes.json、results.jsonl 和 summary.json 落盘。
进程失败返回非零，已完成请求结果仍保留。

同前缀率为 100%。当前框架在 prefix match 时保留至少一个输入 token，
page=128 时 65536 输入的预期缓存命中为 65408，即 99.8047%，剩余 128 token
在首 token 前完成。脚本逐 DP 检查并在正式请求中再次检查 cached_tokens>=65408。
TPOT 从首个输出事件之后计时，排除 TTFT 和这部分补算。
每题 TPOT=(末输出事件时间-首输出事件时间)/(末输出token数-首输出token数)。
summary 同时报告请求均值、最慢请求均值和全部请求是否低于 6ms，单位毫秒。
此数值包含 HTTP 流式传输开销。若要分析设备每步耗时，需补采 profiler。
调度日志中的各 DP running-req 应为 4，npu graph 应为 True；短暂起步和结束阶段
允许有未满批次。正式测量有 1024 个输出 token，KV 长度随生成从 65536 增长。

## 验证状态

本地使用微型 safetensors 检查专家过滤、router 切片、38 层配置和 Attention 保留。
使用模拟原生 SSE 服务检查八个 DP 的预热/探测、32 条请求分配和缓存校验。
绿区完整权重裁剪、起服、显存容量和 6ms 目标均需实机验证。
