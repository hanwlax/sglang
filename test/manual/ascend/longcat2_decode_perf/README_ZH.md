# LongCat-2.0 单机 64K / 1K Decode 性能准备

此方案保留 38 个 block，每个 block 的两段 Attention 和两段 dense MLP。
默认从每层保留前 12 个 routed experts，moe_topk 沿用原值 12。
原配置若为 768 routed / 128 identity，则裁为 12 routed / 2 identity，
保持候选专家的数量比例，并保留 zero_expert_type。router 中的 routed 行和
identity 行分别保留对应的原始行。
Attention、Indexer、量化、RoPE、OE 和 dense MLP 的尺寸沿用原配置。
裁剪后权重用于性能实验，输出没有原模型的精度含义。

TP8 / attention DP8 / EP1 对应 attention TP1、MoE TP8，每卡一组完整 Attention，
每个 DP 同时四条请求，全机 32 条。dense MLP 仍沿用框架的 TP 路径。
每张卡持有 12 个 routed experts 的 TP 分片。2048 的专家中间维度切分后为 256，
满足 block-FP8 的 128 对齐。专家数量只需能被 EP 整除，EP1 时无需为 8 的倍数。
MoE 使用 standard dispatcher 和原生 NPU block-FP8 grouped GEMM。
裁剪目的是减少常驻权重以适配单机，保留完整网络深度、top-k 和专家 MLP 尺寸。
相同候选比例不能保证相同的实际 identity 激活数。缩小专家池还会改变 router
计算量、grouped GEMM 分组、负载分布和权重缓存复用。因此此配置是近似性能实验，
原模型计算量及性能等价性尚未验证。PERF_PREPARATION.json 明确记录这一限制。
仅改变 config 无法保证原始逐 token 路由负载；严格复现需使用原模型的路由轨迹，
并在算子层维持逻辑专家分组和通信布局。完整原模型的 TPOT 仍需完整部署验证。

早期提交 76963ffd342e 的 e16 / zero=0 方案改变了实际参与 MLP 的槽位数，
该方案只适合装载检查。此前已生成的 e16 模型需重新准备本轮近似实验。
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
  --dest /mnt/share/weight/LongCat-2.0-FP8-perf-e12-tp8 \
  --experts 12 --ep-size 1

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
export SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=1
export SGLANG_SET_CPU_AFFINITY=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export TORCH_NPU_DEVICE_CAPABILITY=8.0
export SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8=0
export SGLANG_NPU_USE_MLAPO=0
export ASCEND_USE_FIA=1

python3 -m sglang.launch_server \
  --model-path /mnt/share/weight/LongCat-2.0-FP8-perf-e12-tp8 \
  --tokenizer-path /mnt/share/weight/LongCat-2.0-FP8 \
  --quantization fp8 --trust-remote-code \
  --served-model-name LongCat-2.0-perf \
  --device npu --attention-backend ascend --dtype bfloat16 --kv-cache-dtype bf16 \
  --nnodes 1 --node-rank 0 --tp-size 8 --attn-dp-size 8 --ep-size 1 \
  --enable-dp-lm-head \
  --moe-a2a-backend none --moe-runner-backend auto \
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

run.py 保存服务和模型信息，检查 TP8/DP8/EP1、MoE A2A=none、32 请求上限、NEXTN 关闭、radix 开启。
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

若另测 EP8/DeepEP 配置，可用 prepare.py model --experts 96 --ep-size 8，
并在 run.py 中传 --ep-size 8，服务侧对应设置 EP8 和 DeepEP。
