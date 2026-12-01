# 950DT 单机裁层 INT8 / FP8 激活对照

本工具基于 `longcat2.0-ascend-ops` 的 `caa0e1ba9303`。两轮服务在同一台机器串行运行，使用相同源代码、裁层策略、tokenizer 词表、TP/EP、输入 ID 和 ascend_ops 预填充策略。适用于固定前缀的 eager EXTEND。两边实际加载几个 block 就逐个采几个。默认用 Eliza fixture 的前 128 个 ID，保存位置 108–127。一次只发一个请求。此采集不会重现 GPQA 数万步自由 decode 的状态。

## 从拉取开始

在绿区原容器的 Bash 中执行。若工作目录已存在，复用已检出的同一提交。

```bash
cd /mnt/share/hanwlax/workspace/sglang
git fetch https://github.com/hanwlax/sglang.git refs/heads/longcat2.0-ascend-ops-activation-slices
export W=/mnt/share/hanwlax/workspace/sglang-ascend-ops-slices
git worktree add --detach "$W" FETCH_HEAD
git -C "$W" log -1 --oneline
export P=/mnt/share/hanwlax/workspace/progress/longcat2_0
export T="$W/scripts/longcat2_950dt"
```

## 起服和重放

在两份已跑通的单机裁层启动脚本中确认服务子进程用 `$W/python`。若脚本重设 PYTHONPATH，在 python3 -m sglang.launch_server 之前加入以下三行。包路径应在新工作树中。

```bash
export PYTHONPATH="/mnt/share/hanwlax/workspace/sglang-ascend-ops-slices/python${PYTHONPATH:+:$PYTHONPATH}"
export LONGCAT_CAPTURE_SLICES=1
python3 -c 'from sglang.srt.models import longcat_slices as s; print(s.__file__, s.ENABLED, flush=True)'
```

沿用现有权重和算子安装。例：一机 8 卡为 TP8 / EP8，attention DP、CP、DCP、PP 均为 1。两轮使用相同 `--moe-a2a-backend ascend_ops` 与相同的 ascend_ops 配置、BF16 KV、单请求。INT8 主模型使用 `--quantization compressed-tensors`，FP8 使用 `--quantization fp8`。本次诊断移除 speculative 参数，关闭图（`--disable-cuda-graph`），chunked-prefill-size 至少等于请求长度。保留原有 HCCL 等机器配置。启动脚本有硬编码路径时，以服务子进程启动前打印的路径为准。

先启动 INT8。服务 ready 后在同机另一个 shell 执行以下命令。保持服务端和客户端可见同一个 `$P` 挂载。正常结束时，标准输出只有采集目录；错误返回非零。

```bash
export W=/mnt/share/hanwlax/workspace/sglang-ascend-ops-slices
export T="$W/scripts/longcat2_950dt"
export P=/mnt/share/hanwlax/workspace/progress/longcat2_0
cd "$P"
set -o pipefail
python3 "$T/activation_slices.py" capture int8 --tp 8 | tee "$P/int8.slice.path"
```

按原流程停止 INT8，启动 FP8，重复请求。以下命令在客户端 shell 中执行。

```bash
python3 "$T/activation_slices.py" capture fp8 --tp 8 | tee "$P/fp8.slice.path"
A=$(cat "$P/int8.slice.path")
B=$(cat "$P/fp8.slice.path")
python3 "$T/activation_slices.py" compare "$A" "$B" > "$B/vs_int8.jsonl"
grep -F 'layer.output"' "$B/vs_int8.jsonl"
```

非默认端口加 `--url http://127.0.0.1:端口`。自有请求在两轮都加 `--ids /path/to/ids.json --tokens N`。输入为整数 JSON 列表或含 `prompt_ids` 的对象，截取前 N 个；实际长度至少 20 且可被 TP 整除。若要分析某次错误之前的上下文，可把原 prompt IDs 和同一段已生成的 IDs 连成固定输入。运行目录还保留 `request.json`、`response.json`、`server.json`、各 rank 的 `DONE_TP*.json`。请求被分块、命中前缀导致位置不全，或漏开采集时，客户端会报缺失清单。

## 保存的逻辑节点

| 范围 | 实际计算路径上的输出 |
| --- | --- |
| 每个 block | layer.input、layer.branch（合并后尚待残差更新的分量）、layer.residual、layer.output（应用该更新后的完整输出）；最后一个 block 另有 model.final_norm |
| 两段 Attention | boundary 准备后的输入/残差、fused QKV A、Q/K RMSNorm 后的 Q LoRA/K、Q B、拆分的 Q/K 位置分量、吸收 K 权重后的 Q、旋转后的 Q/K、Indexer 投影和归一化、Indexer 旋转后 Q 和缓存写入 K、权重及选中的索引槽、稀疏 Attention、V BMM、O 投影、本地输出 |
| 两段 dense MLP | 实际输入、gate_up_proj、SwiGLU、down_proj、分支输出 |
| MoE | router logits、处理 identity 前的全局 top-k ID 和实际缩放后的权重、送入 dispatch 的 ID 和权重、各专家收到的输入、W13、activation、W2、可用的 per-token scale、合并输出、identity 和对齐行并加回 identity 的输出 |

文件记录实际执行且有可见 Tensor 的边界。复用索引的层可有索引结果而没有新的 Indexer 投影。融合 W13+激活时只存在融合输出。量化器和设备内核私有 UB、中间累加器等不在该目录。专家名 `moe.expert<ID>` 使用全局编号，只为最后 20 个位置实际路由到的专家保存行。AllGather 使用现有 expanded row map，AllToAllV 将诊断用的 token/专家标签按原 split 单独交换一次，再按本地实际 permute 取行。探针不替换生产的路由或专家计算；CPU 拷贝和附加交换会影响时序，采集过程不用于测吞吐或排除竞态。

## 比较和查看

### 单机 GPQA 长前缀 2048 / 4096

在同一工作树更新本分支。沿用单机 TP8/EP8 ascend_ops、attention DP1、关图关 NEXTN 的裁层启动脚本及 `LONGCAT_CAPTURE_SLICES=1`。两份启动脚本设置 `--chunked-prefill-size 4096`，`--max-prefill-tokens` 至少 4096；若已有更大值可保留。实际输入容量必须能容纳 4096 个 token，再生成 1 个 token。启动日志的 `max_req_input_len` 应大于 4096。用以下客户端命令准备一份共用前缀：

```bash
P=/mnt/share/hanwlax/workspace/progress/longcat2_0
T=/mnt/share/hanwlax/workspace/sglang-ascend-ops-slices/scripts/longcat2_950dt
D="$P/activation_slices/gpqa_generic_2048_4096"
gp() { python3 "$T/gpqa_long_prefill.py" --work "$D" "$@"; }
# 若已有原始 ID，运行这一条（整数列表，或含 prompt_ids/input_ids 和可选 output_ids 的 JSON）
gp prepare --ids /实际路径/gpqa_token_ids.json
# 若只有预测文本，改用这一条。PRED 是当时 prepare 七题时读取的原始 JSONL
gp prepare --predictions "$PRED" --manifest "$P/gpqa_replay/serven.json" \
    --case generic --tokenizer /mnt/share/weight/LongCat-2.0-FP8-cut
```

两种 prepare 任选其一。文本模式按 manifest 行号、消息和哈希核对原题，使用本地 tokenizer 的 chat template 和最长前缀所需的回答内容构造固定 ID。若有非空 reasoning_content，使用该字段；否则使用 content。长度不足会报错。重建结果的 SHA256 和来源保存在 `$D/prefix.json`，不将重分词认作原服务发出的逐 token ID。

```bash
# INT8 服务就绪，依次发 2048 和 4096 两个请求
gp capture int8
# 停 INT8，启动 FP8，服务就绪后
gp capture fp8
# 在同一客户端 shell 执行，只用 CPU
set -o pipefail
gp compare | tee "$D/summary.txt"
```

四个完整采集目录由 `$D/{int8,fp8}-{2048,4096}.path` 记录；同一实验重试会核验并复用已完成请求。两种长度的完整逐节点筛查在各自 FP8 目录的 `prefill_screen.jsonl`。跨长度摘要 `$D/length_comparison.jsonl` 选取层输入输出、两段 Attention 的输入侧投影、索引槽、Attention 输出以及 MoE 路由和合并边界。先在每个长度内部用 INT8 作参考，再对相同节点、相同 TP 的相对 L2 求百分点差。末 20 行分别是位置 2028–2047 和 4076–4095，内容也不同；该实验筛查长前缀敏感节点。索引槽的集合变化统计仅覆盖保存的前 30 槽。

### 单次采集的数值筛查

用 CPU 对两次完整采集的窗口做首轮偏差筛查：

```bash
python3 "$T/screen_prefill.py" "$A" "$B" | tee "$B/prefill_screen.txt"
```

默认在误差 RMS 大于 `1e-5 + 0.10 × INT8窗口RMS` 时标 RMS，最大绝对误差大于 `1e-5 + 1.0 × INT8窗口RMS` 时标 PEAK；任一侧出现非有限值标 NONFINITE。阈值是排查起点，可用 `--atol`、`--rtol`、`--peak-rtol` 调整。终端逐层显示完整层输出中最值得检查的 TP 窗口、自然路由中集合变化和槽位变化行数最多占比的 TP，以及最早命中 block 的节点。FIRST_FLAGGED_BLOCK 包含层输入和内部分支，需结合各节点的输入解释；只表示采样窗口越过阈值。REPORT 指向 FP8 目录下的 `prefill_screen.jsonl`，逐节点、逐 TP 保留原始尺度、误差、可比行数和覆盖状态。没有共同专家行、布局不符、只有一侧存在或量化编码等情况不会计作数值通过。

每项最多 20×30，以源位置和同一 TP rank 的本地特征列为坐标。大于二维的张量将后续维度按原顺序展平。20 行按整条请求的位置计算，TP 行分片仅保留交集。列也是局部窗口；一个 head 或专家切片中的前 30 列不能代表所有 head 或通道。

`vs_int8.jsonl` 输出 INT8 窗口 RMS、FP8 RMS、误差 RMS、最大绝对误差、该处两方实际值和 `relative_l2 = ||FP8-INT8||₂ / ||INT8||₂`。INT8 窗口范数为零时该比值为 null。nonfinite 单列计数，误差指标仅基于双方都有限的元素。每行是一对物理上可对齐的 rank/节点窗口，缺失、布局不同及无共同专家行会有状态项。专家仅比同 token 同专家；路由权重按全局专家匹配。索引槽位置比较和不可直接数值比较的量化编码另列。对称 INT8 单 token 单浮点 scale 可用时，专家输入及激活另存 dequantized 窗口，对应的 BF16/FP16 实值也使用同名节点。scale 布局不同应按实际量化约定另行解码。

用之前的矩阵网页分别打开两次采集，选同一个 block、节点和 TP；专家节点还应对照行的原始 token 位置。网页也可以直接指定单个 `.pt`。

```bash
python3 "$T/view_matrix.py" --root "$A" --label INT8 --port 8765
# 在另一个终端，先恢复 T 和 B
python3 "$T/view_matrix.py" --root "$B" --label FP8 --port 8766
```

若某节点有突增，先查路由一致性，再对该点扩大行、列或 head 覆盖及做实际输入的独立算子参考。两种权重之间的相对差异本身不能判定一方算错。

## 单机 8 层 GPQA 固定位置 decode（NPU 图回放）

两份启动脚本保留现有 decode 图、图 batch 档位、TP8/EP8、attention DP1、BF16 KV、ascend_ops、关 NEXTN。保留上轮 eager prefill、chunk 4096 和至少容纳 4097 token 的容量。在实际启动 Python 之前导出以下环境变量，更新分支后顺序重启 INT8、FP8 服务。

```bash
cd /mnt/share/hanwlax/workspace/sglang-ascend-ops-slices
git switch longcat2.0-ascend-ops-activation-slices
git pull --ff-only origin longcat2.0-ascend-ops-activation-slices
export SGLANG_SOURCE_ROOT="$PWD"
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export LONGCAT_CAPTURE_SLICES=1 LONGCAT_CAPTURE_DECODE_GRAPH=1
```

这是诊断图。捕获时记录设备端切片和层输出快照，回放后将第一个真实请求行的前 30 个通道写到 CPU。独占服务并串行发送。环境变量须传入实际 worker；恢复常规服务时移除诊断开关并重启。

```bash
P=/mnt/share/hanwlax/workspace/progress/longcat2_0
T=/mnt/share/hanwlax/workspace/sglang-ascend-ops-slices/scripts/longcat2_950dt
D="$P/activation_slices/gpqa_generic_2048_4096"
set -o pipefail
python3 "$T/gpqa_fixed_decode.py" --work "$D" capture int8 | tee "$D/int8.decode.log"
# 切换到带同样诊断开关的 FP8 服务后
python3 "$T/gpqa_fixed_decode.py" --work "$D" capture fp8 | tee "$D/fp8.decode.log"
python3 "$T/gpqa_fixed_decode.py" --work "$D" compare | tee "$D/decode.compare.log"
```

每个位置只发一个请求。已有 prefix.json 提供真实 GPQA ID 序列，prefill 输入前 2047 或 4095 个 ID，下一步固定为文件中下标 2047 或 4095 的 ID。图内直接采样确认输入 token、位置和 KV 序列长度。客户端要求 8 个 rank 都有该图回放记录，并核对 API 返回的两个 ID。第二个 ID 是模型自然产生的后继。每种权重共两条请求。

路径索引在 `$D/fixed_decode/{int8,fp8}-{2048,4096}.path`。每个目录保存请求、目标 token、响应、每个 rank 的 `PREFILL_TP*.json` 与 `decode_TP*.pt`。PT 中的 `matrices` 按节点名索引。报告 `$D/fixed_decode/decode_comparison.jsonl` 按位置、节点、TP 输出 INT8 基准 RMS、误差 RMS、relative L2、最大绝对差和非有限值计数。TP0 记录层边界、注意力和 MoE 等节点，其余 TP 采集 token 行布局明确的 Attention 节点。路由保持自然选择，路由权重按共有专家 ID 对齐。MC2 内部专家缓冲区需要单独的行映射。
