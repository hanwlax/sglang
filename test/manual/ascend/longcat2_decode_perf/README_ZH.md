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
OE/ngram 大表独立按全局 TP8 分片，word embedding 继续使用 Attention TP。
原始 OE 词表、N/K、分支数、查表结果和投影矩阵尺寸保留。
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
export SGLANG_SOURCE_ROOT="$PWD/longcat2-decode-perf-tools"
bash "$T/run_perf.sh" --check-only
bash "$T/run_perf.sh"
```

run_perf.sh 加载 CANN/ATB 环境，再把框架路径前置到现有 PYTHONPATH。
CANN 的 set_env.sh 提供 pyACL 等 Python 包路径，必须保留。旧版文档直接赋值
PYTHONPATH 会导致服务 worker 找不到 acl，原生 LongCat 导入失败后回退到
Transformers，继而报 config.num_layers 缺失。该错误可通过更新启动脚本修复，
现有裁剪权重无需重建，也无需改 architectures。

--check-only 与正式起服使用相同环境，检查 acl、实际加载的配置和原生模型选择。
应看到 ACL_IMPORT_OK、SGLANG_SOURCE、LOADED_CONFIG 和 NATIVE_MODEL_OK。
正式启动也会先执行检查，通过后才启动服务。可用 CANN_ENV、ATB_ENV、MODEL_PATH、
TOKENIZER_PATH、HTTP_PORT、LOG_FILE 覆盖默认路径和端口。

本分支包含 OE 独立 TP 分片的框架改动，SGLANG_SOURCE_ROOT 必须指向更新后的
工具/框架 checkout。launcher 默认使用自身所属的 checkout，若环境里已有旧
SGLANG_SOURCE_ROOT，需按上面命令重新设置。原容器的已安装 kernel 包继续使用。

## OE 251 GiB 单卡 OOM 的更新方式

原 NgramEmbedding 把 OE 表按 Attention TP 分片。DP8 时 Attention TP1，单卡
申请整张约 251.42 GiB 的 BF16 表，超过 91.75 GiB 显存。
此分支新增可选 ngram_embedding_use_global_tp，launcher 同时把它传给自检和服务。
旧裁剪模型可直接复用。新 prepare.py 会在新生成的 config 中写入这个选项。

```bash
cd /mnt/share/hanwlax/workspace/progress/longcat2_0
git -C longcat2-decode-perf-tools pull --ff-only
T="$PWD/longcat2-decode-perf-tools/test/manual/ascend/longcat2_decode_perf"
export SGLANG_SOURCE_ROOT="$PWD/longcat2-decode-perf-tools"
bash "$T/run_perf.sh" --check-only
bash "$T/run_perf.sh"
```

自检增加 OE_BF16_WEIGHTS，报告原表及 TP8 每卡权重估算。251.42 GiB 表分片后约
31.43 GiB/卡，其他权重、KV、workspace 和图缓存需另外计入，最终容量以起服为准。
各 DP 的 OE IDs 先汇集，再对本卡词表分片查表，求和后还原对应 DP 的结果。
该过程复用现有 DP gather/scatter，支持每组不同请求、空闲 DP 和变长 batch。
新增一次 ID gather 和一次结果 all-reduce，TPOT 包含其耗时。
Attention DP8 和 MoE TP8 的布局继续使用前述配置。

省略的服务参数采用默认值 EP1、moe_a2a_backend=none、moe_runner_backend=auto。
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
配置解析兼容当前 /get_server_info 的顶层字段及旧适配器的 server_args 嵌套字段。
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
CPU/Gloo 8 进程检查了每 DP BS4、变长/空闲 DP、全空 batch 的 OE 查表和投影结果，
并检查权重分配缩为 1/8 且词表/投影尺寸一致。NPU 图捕获与 HCCL 仍待绿区验证。
绿区完整权重裁剪、起服、显存容量和 6ms 目标均需实机验证。

若另测 EP8/DeepEP 配置，可用 prepare.py model --experts 96 --ep-size 8，
并在 run.py 中传 --ep-size 8，服务侧对应设置 EP8 和 DeepEP。

## 稳态 decode 采集（保持当前服务配置）

更新客户端工具即可，不需要为此次采集重新裁剪权重或重启服务。
先保存未开启 profiler 的基线，再单独跑下面的诊断轮。采集期间不要发送其他业务请求，
不要同时运行其他 profiler。客户端与服务运行在同一台主机，输出目录必须是新绝对路径。

```bash
cd /mnt/share/hanwlax/workspace/progress/longcat2_0
git -C longcat2-decode-perf-tools pull --ff-only
T="$PWD/longcat2-decode-perf-tools/test/manual/ascend/longcat2_decode_perf"
stamp=$(date +%Y%m%d_%H%M%S)
prof="$PWD/d64k_profile_$stamp"
out="$PWD/d64k_profile_client_$stamp"
python3 "$T/run.py" --data d64k_o1k_b32 --out "$out" \
    --profile-dir "$prof" --profile-after-tokens 128 --profile-steps 4
python3 "$T/profile_summary.py" "$prof" --top 20 | tee "$out/profile_summary.txt"
grep -E 'Decode batch|Profiling|profiling' serve_d64k.log | tail -n 48
cat "$out/profile_request.json"
```

脚本仍完成八个 DP 的预热和缓存探测，再发 32 条输出 1024 token 的请求。
所有正式请求均收到至少 128 token 后，才调用 /start_profile，传入 num_steps=4；
服务端自动停止和导出，不需要手动 /stop_profile。CPU/GPU 是本分支 HTTP 参数名，
NPU 平台会映射到 torch_npu 的 CPU/NPU activities。关闭调用栈，记录形状和详细迭代标记。
profile_request.json 保存实际参数、触发时每条请求的 token 数及接口响应。
HTTP 成功仅证明启动请求被接受；须结合服务日志和落盘 CSV 确认采集完成。
检查稳定阶段各 DP running-req=4、npu graph=True。日志路径若用 LOG_FILE 改过，
上面 grep 应改为实际服务日志。若 CSV 尚未生成，先看自动停止和导出日志，不要重复发采集。

诊断轮 summary.json 的 latency_run_kind=profile_overhead_included，不能拿它替换
未采集的 TPOT 基线。profile_summary.py 优先读 kernel_details.csv，缺失时读
op_statistic.csv。按文件和设备分别列出前 20 项名称、类型、调用次数、总时间及平均时间。
不同 stream 的 task 可以重叠，总时间之和不等于墙钟时间；task 时间线范围/区间并集
也不代表完整 decode 步耗时。不同进程的 device ID 可能均为 0，需保留完整文件路径。
本轮先据此找热点；不将 task 总和直接除以 4 当作 TPOT，也不从名称推定瓶颈。

源码依据：managers/io_struct.py 的 ProfileReq 和
managers/scheduler_components/profiler_manager.py 的 _profile/_profile_batch_predicate。
CPU 测试覆盖全部请求到达阈值后才采集，以及重叠 task 和不同设备分开统计。
本地模拟不能替代绿区 NPU profiler 的实际采集验证。

### HCCL 控制任务与计算任务的区间核查

若 trace 的 NPU cat 为空，或者 HcclLaunchAicpuKernel 累计时间与 step 的
Communication 字段明显不一致，读取已有 kernel_details.csv：

```bash
git -C longcat2-decode-perf-tools pull --ff-only
python3 "$T/profile_intervals.py" "$prof" --devices 0 7 --top 8 \
  | tee "$out/profile_intervals.txt"
```

不重启、不发推理请求，也不需要 NPU。输出按 CSV 核心类型的统计、三类名称的
区间并集（hccl_launch、hcom_named、other_tasks），以及 HCCL launch 与其他
任务重叠/独占的时间。名称分类仅是字面匹配，不等同于 profiler 的 Computing/
Communication 分类；独占区间也不是删除该任务能获得的加速收益，因为依赖仍存在。
同时按类型、核心、输入 shape/dtype 列出其他热点任务，保留原始核心标签。
时间覆盖完整采集窗口，不按 CPU step 提交时长切分异步设备任务。
--devices 对应 CSV 的 Device_id，默认可省略以输出全部设备。

## 实验 1：在加载阶段准备连续的 MLA BMM 权重

默认关闭。模型 override npu_mla_contiguous_bmm_weights=true 仅在 NPU 的
LongCat 专用 post_load_weights、非 DeepGEMM BMM 路径生效。改变派生 BF16
w_kc/w_vc 的物理 stride，保持 shape、元素值、量化/反量化和前向 BMM 调用不变。
原路径保留非连续转置视图，aclnnTransposeBatchMatMul 在接收这些权重时需要
Contiguous；当前采集中的两个大权重 Transpose 合计约 2.24 ms/步。
消除这些转置是待验证的目标，不是已测得的加速结果，也不能单独将 41 ms 降到 6 ms。

先结束当前服务，在空闲且健康的卡上执行下面的数值检查。探针使用合成 BF16
派生权重和现有 NPU BMM，不执行 FP8 权重加载，也不测性能。检查 QK/V 两次
BMM，在 tokens=1/4/8 时原布局与新布局输出逐元素相等；任何不相等均返回非零，
此时不要启用服务实验。检查健康状态、source CANN/ATB 环境后执行：

```bash
cd /mnt/share/hanwlax/workspace/progress/longcat2_0
git -C longcat2-decode-perf-tools pull --ff-only
export SGLANG_SOURCE_ROOT="$PWD/longcat2-decode-perf-tools"
T="$SGLANG_SOURCE_ROOT/test/manual/ascend/longcat2_decode_perf"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
timeout 60 npu-smi info -i 0 -t health
python3 "$T/check_mla_bmm_layout.py" --device 0 | tee mla_bmm_layout_check.txt
```

健康状态必须为 OK，数值检查必须全部 exact=true 且打印 PASS。再启动实验服务：

```bash
MODEL_OVERRIDE_ARGS='{"ngram_embedding_use_global_tp":true,"npu_mla_contiguous_bmm_weights":true}' \
LOG_FILE=serve_d64k_contiguous_bmm.log bash "$T/run_perf.sh"
```

本次服务必须使用更新的 SGLANG_SOURCE_ROOT。每个 rank 的首个 Attention 会打印
LONGCAT_MLA_BMM_LAYOUT contiguous=True 和实际权重 shape/stride。
另一个终端保持原 64K/1K/BS32 数据和所有其他参数不变，测量不带 profiler 的 TPOT：

```bash
T="$PWD/longcat2-decode-perf-tools/test/manual/ascend/longcat2_decode_perf"
out="d64k_contiguous_bmm_$(date +%Y%m%d_%H%M%S)"
python3 "$T/run.py" --data d64k_o1k_b32 --out "$out" && cat "$out/summary.json"
grep -F LONGCAT_MLA_BMM_LAYOUT serve_d64k_contiguous_bmm.log
```

回退：结束本次服务，再以 launcher 默认 MODEL_OVERRIDE_ARGS（仅 OE 分片）重启。
CPU 回归已覆盖布局值/stride 及 QK/V 数学等式；NPU 数值探针、真实服务图捕获、
Transpose 是否消失与实际 TPOT 仍由绿区实测确认。模型热更新时 bind_or_assign
可能保留已有存储布局，本实验要求从新进程启动，不使用运行中权重切换。

## 实验 2：SFA 相同契约的单算子筛选

连续权重布局后的 profile 已确认每卡少 608 次向量任务，当前最大的单项仍为
SparseFlashAttention：BS4、64 heads、NoPE512/RoPE64、TopK2048、page128。
bench_sfa.py 比较 torch_npu.npu_sparse_flash_attention 与已安装包注册的
torch.ops.npu.sgl_sparse_flash_attention。不改服务代码，不替换 Indexer，
不改 TopK、层数、dtype、矩阵维度或量化方案。不能用只支持 BSND、KV8192、
固定 scale=1/24 的 CCE 路径替换当前 TND/PA、64K、Yarn scale 场景。

先结束本任务的模型服务，使用空闲健康的卡，避免其他负载干扰。更新后执行：

```bash
cd /mnt/share/hanwlax/workspace/progress/longcat2_0
git -C longcat2-decode-perf-tools pull --ff-only
T="$PWD/longcat2-decode-perf-tools/test/manual/ascend/longcat2_decode_perf"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
timeout 60 npu-smi info -i 0 -t health
set -o pipefail
out="sfa_compare_$(date +%Y%m%d_%H%M%S)"
python3 "$T/bench_sfa.py" --device 0 --out "$out" --compare-sgl \
  | tee "${out}.log"
```

设备健康须为 OK。脚本先跑小用例，再跑实际 decode shape：query=[4,64,512]，
KV=[769,128,1,512]，RoPE64，indices=[4,1,2048]，block_table=[4,544]。
KV len=65668，前 65536 token 的物理页共享，各请求尾页独立；索引覆盖 init16、
local1024 和中间1008个随机位置。默认轮换四份独立 cache，减轻只重复一层
KV 导致的热缓存偏差；可用 --cache-banks 1 补测热缓存，但不能混作同一配置。
输入数值为合成 BF16，不是实际层激活。

每个候选先对全部输出做 CPU FP64 参考比较，报告最大绝对误差、RMS 和相对 L2。
门槛 max_abs<=0.001、relative_l2<=0.01 仅适用于本脚本缩放后的合成数据，
不作为通用 SFA 精度标准或模型精度认证。筛选通过后预热5次，NPU profiler
采20次目标调用。计时来自 kernel_details.csv，不使用 Python wall clock；
这是 eager 单算子 task 时间，不能代替图模式服务 TPOT。默认不自动切换服务后端。
若单次调用产生多个 kernel，task_sum_us_per_call 是累计时间，非墙钟时延；
single_task_per_call 明确标识是否每次只有一个 SFA task。

回传 SFA_CHECK/SFA_PROFILE 输出和 summary.json。若出现 SKIP_SGL，说明当前
安装包未注册该入口；不要据本机其他 kernel 源码分支推断绿区安装版本。
metadata.json 保留软件版本、包路径、原生 schema 和采集参数。CPU 自检：
python3 "$T/bench_sfa.py" --cpu-self-test，仅验证页映射/参考实现，不触发 NPU。

接口查证：KG 节点
canndocs_docs_zh_opslib_ascendiropslist_ascend950opslist_ops_sparseflashattention_max_batch_size_64，
score=0.917694，source_file=
ascend-doc/cann-docs/docs/zh/ops-lib/ascendir-ops-list/ascend950_ops_list/ops/SparseFlashAttention.md。
实际服务调用以本分支 ascend_backend.py 和绿区安装包 schema 为准。

### 绿区 SFA 对照结果与下一步

2026-11-30 的 sfa_compare_20261130_191132：目标 shape 下 torch_npu 为
81.58215 us/调用，sgl 为84.71225 us/调用，后者约慢3.84%；小用例分别为
14.40615/16.9917 us。目标用例四份 cache 的 CPU FP64 参考相对 L2 约
0.228%--0.233%，最大绝对误差约0.000164--0.000173，两者均通过合成输入筛选。
本轮未观察到换 SFA 入口的收益，服务继续使用 torch_npu。逐项误差统计相同
不等于已经直接做过两个完整输出张量的 bitwise 比较。

四份采集都记录到20次目标 task。旧脚本停止时仍处于 RECORD 状态，触发
Incorrect schedule 警告；目前已改为显式 warmup -> RECORD_AND_SAVE -> NONE，
在结束前导出 active step。此次已观察到的20次 task 结果保留，不为该警告单独
要求重跑；修正后的 NPU exporter 行为仍需后续实际运行确认。

下一步审查自定义 MlpLightningIndexer 的流水/分核。普通全局 TopK 不含
init16/local1024 语义，不能直接替换；且以下固定提交的官方文档注明950DT
普通 lightning_indexer 不支持 FP32 weights，而当前自定义算子使用 FP32。
参考：https://github.com/Ascend/op-plugin/blob/255eb455f9e569df3a617eb39685d91400400299/docs/zh/custom_APIs/torch_npu/torch_npu-npu_lightning_indexer.md
实际已安装 SDK 若有扩展支持，需另行核验，不能由通用 Tensor 签名推定。

只读检查（不导入 torch/sgl_kernel_npu、不访问 NPU、不发请求）：

```bash
git -C longcat2-decode-perf-tools pull --ff-only
python3 "$T/inspect_indexer.py" \
  "$PWD/d64k_contiguous_profile_20261130_185325"
```

输出 KERNEL_PROVENANCE 与一条完整 INDEXER_COUNTERS（包含已有硬件指标和
Block Num 等原字段）。若安装元数据能定位源码目录，则附带该目录 Git HEAD、
状态和三个 Indexer 文件 SHA256；可追加 --kernel-source /实际编译源码目录。
源码 checkout HEAD 不能单独证明当前二进制来源，wheel/direct_url 信息也一并保留。
该检查用于避免基于不同版本的 tiling/kernel 盲改；没有新增 kernel 或性能结论。
