# 单机 FP8 固定位置 4095 的 MoE 路由对照

在 950DT 绿区容器更新现有采集工作树。以下用该容器的 remote 名 `mine`。

```bash
cd /mnt/share/hanwlax/workspace/sglang-ascend-ops-slices
branch=longcat2.0-ascend-ops-activation-slices
git fetch mine "$branch" && git switch "$branch" && git merge --ff-only FETCH_HEAD &&
    git rev-parse --short=12 HEAD && test -f scripts/longcat2_950dt/gpqa_route_detail.py
```

启动现有 FP8 八层服务，在启动 Python 前设置下面的环境变量，然后重启一次以重新录图。沿用上轮单机 TP8、EP8、attention DP1、ascend_ops、decode 图开启、NEXTN 关闭、eager prefill 和 chunk 4096。启动成功后，独占服务运行客户端。

```bash
export SGLANG_SOURCE_ROOT=/mnt/share/hanwlax/workspace/sglang-ascend-ops-slices
export PYTHONPATH="$SGLANG_SOURCE_ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
export LONGCAT_CAPTURE_SLICES=1 LONGCAT_CAPTURE_DECODE_GRAPH=1 LONGCAT_CAPTURE_ROUTE_DETAIL=1
python3 -c 'from sglang.srt.models import longcat_slices as s; print(s.__file__, s.ROUTE_DETAIL); assert s.ROUTE_DETAIL'
```

```bash
T=/mnt/share/hanwlax/workspace/sglang-ascend-ops-slices/scripts/longcat2_950dt
D=/mnt/share/hanwlax/workspace/progress/longcat2_0/activation_slices/gpqa_generic_2048_4096
set -o pipefail
python3 -u "$T/gpqa_route_detail.py" capture --work "$D" 2>&1 | tee "$D/route_detail.log"
```

`RUN` 行给出本轮目录。脚本用两个新请求对照完整 4096-token prefill 的最后一行与真实图 decode 的位置 4095、输入 token 444。原始 PT 位于 `prefill.path` 和 `fp8-4096.path` 指向的目录；结果写入本轮 `route_detail.json`。用 `python3 "$T/gpqa_route_detail.py" report --work "$D" --run "$RUN"` 可重新分析，`RUN` 取终端打印的目录。

L3/L4 保存实际 top-k 输入的全部 896 个分数，报告第 12/13 名分差和进出专家两侧的名次区间（含并列）。L4 从 combine 前的 W2 输出取前 30 个通道。脚本根据有效源路由核对 MC2 专家行数，在所属专家区间用 128 通道输入特征识别该 token；行归属有歧义且 W2 值不同时报告错误。每一侧以真实路由权重重建 FFN 和 identity 之和，与同侧实际分支输出核对。`closure_over_delta` 是两侧重建残差之差的 RMS 除以实际分支差异 RMS。各组的向量可以相消，不能直接把各组 RMS 相加。

## 追踪 L4 专家 570 的排名变化

第一步在绿区用已有 RUN 离线分析，无需启动服务。工作树需包含 `gpqa_router_replay.py`。

```bash
T=/mnt/share/hanwlax/workspace/sglang-ascend-ops-slices/scripts/longcat2_950dt
D=/mnt/share/hanwlax/workspace/progress/longcat2_0/activation_slices/gpqa_generic_2048_4096
RUN="$D/route_detail_41491fdf5577"
python3 "$T/gpqa_router_replay.py" scores --work "$D" --run "$RUN"
```

回传 `VERIFIED DECODE`、`SCORE 4 570`、`SCORE 4 784` 和 `REPORT`。分数差统一取 decode − prefill。`signed_delta.rank_min/max` 是该增量在全部 896 个专家中从大到小的并列名次区间；`abs_delta` 按变化的绝对值排序。报告 `router_scores.json` 保存按全局专家 ID 排列的完整增量、实际换位和两侧截点。若需解释输入对 570 升幅的贡献，再进行第二步。

第二步需一次 FP8 服务重启和两条请求。保持前文的权重、并行、chunk、图和 NEXTN 配置，在同一 launcher 中原三个探针开关之后增加以下内容，重新录制 decode 图。

```bash
export LONGCAT_CAPTURE_ROUTER_REPLAY=1
python3 -c 'from sglang.srt.models import longcat_slices as s; print(s.__file__, s.ROUTER_REPLAY, flush=True); assert s.ROUTER_REPLAY'
```

服务就绪后，用前文设置的 T 和 D 串行执行：

```bash
set -o pipefail
LOG=$(mktemp "$D/router_replay_XXXXXXXX.log")
python3 -u "$T/gpqa_route_detail.py" capture --work "$D" | tee "$LOG" &&
  RUN=$(awk '$1 == "RUN" {print $2}' "$LOG") &&
  python3 "$T/gpqa_router_replay.py" replay --work "$D" --run "$RUN"
```

每侧采 L4 router 的一行完整输入和原始 logits，各存一份实际加载的 classifier 权重、可选 bias 和选路校正 bias。仅在对应 rank 写盘。CPU 回放先核验 8 个 rank、位置、前缀、原 30 通道切片和两侧参数。回传本轮 `ROUTE 4`、`REFERENCE`、`REPORT`；`router_replay.json` 同时包含本轮分数排名。

用三项**带符号的分数差**解读 570（以及本轮实际换入/换出专家）。`input_term` 用同一份 FP64 线性投影、softmax 和选路 bias，分别计算两侧真实输入的选择分数后作差。`logits_residual_term` 将参考 logits 换为两侧实测 logits 后所增加的差值。`scoring_residual_term` 是再换成两侧实际选择分数增加的差值。三项之和等于 `observed_delta`。同时看每侧 residual 和参考排名，避免两侧误差相消；若投影残差显著，后续才需冻结同一输入做两种设备执行形状的对照。此处是 CPU 数学参考，结论范围为该固定位置。

## L3 分支和 L4 attention 对专家分数的全宽对照

需拉取带 `LONGCAT_CAPTURE_UPSTREAM_REPLAY` 的版本。保留前四个探针开关，在原 FP8 launcher 启动 Python 之前再加两行，然后重启一次，沿用相同八层权重、图、chunk 和并行配置：

```bash
export LONGCAT_CAPTURE_UPSTREAM_REPLAY=1
python3 -c 'from sglang.srt.models import longcat_slices as s; print(s.__file__, s.UPSTREAM_REPLAY, flush=True); assert s.UPSTREAM_REPLAY'
```

在服务就绪后独占、串行执行：

```bash
T=/mnt/share/hanwlax/workspace/sglang-ascend-ops-slices/scripts/longcat2_950dt
D=/mnt/share/hanwlax/workspace/progress/longcat2_0/activation_slices/gpqa_generic_2048_4096
set -o pipefail
LOG=$(mktemp "$D/upstream_XXXXXXXX.log")
python3 -u "$T/gpqa_route_detail.py" capture --work "$D" 2>&1 | tee "$LOG" &&
  RUN=$(awk '$1 == "RUN" {print $2}' "$LOG") &&
  python3 -u "$T/gpqa_router_replay.py" upstream --work "$D" --run "$RUN" 2>&1 | tee -a "$LOG"
```

回传 `VERIFIED DECODE`、`ROUTE 3`、`ROUTE 4`、`WIDE` 和最后的 `REPORT`。目标行补采 L3 MoE 输入、含 identity 的分支、L3 输出、L4 attention 输入残差和 MoE 输入残差的完整隐藏维。参考计算使用从两侧核对过的 L4 post-attention RMSNorm 与 router 参数。先比较 `endpoints` 两侧观测/参考的排名与误差、`sum_of_shifts_error_rms`；端点参考若无法复现实际换位，混合输入结果只供参考模型分析。对于基线接近第 12 名的专家，也要结合端点误差和本轮分差解读越界。

`experiments` 将一个分量的 decode − prefill 变化加到完整 prefill 残差，再从完整 decode 残差撤回同一变化，分别重算归一化和全部 896 个分数。报告分数变化、反事实分数和排名。`L3_moe_total` 同时包含 identity 和其余 MoE；`L3_moe_minus_identity` 含分支合并舍入。`L3_output_minus_moe` 含其余分支、残差及合并舍入。`L3_to_L4_handoff` 核对跨层连接。`L4_attn0_residual_increment` 覆盖 attention 前后的整个残差更新。这些是固定其他实测分量的 CPU 干预，不能把非线性的分数效应直接相加或外推到自然生成轨迹。

## 拆解 L3 输出扣除 MoE 后的变化

8192 通道对照 RUN `route_detail_8f82250636bc` 中，单独加入 `L3_output_minus_moe` 使 570 在参考模型中从第 87 升到第 9，撤回后从第 9 降到第 107。该 RUN 缺少拆解这项所需的四条全宽残差。沿用上一节的配置、前缀和五个开关，在 launcher 中新增 `export LONGCAT_CAPTURE_L3_RESIDUALS=1`，可用 `python3 -c 'from sglang.srt.models import longcat_slices as s; print(s.__file__, s.L3_RESIDUALS); assert s.L3_RESIDUALS'` 核对，再重启一次。

复用上一节的两请求 capture 命令，取本次新 RUN，把最后回放命令的 `upstream` 改为 `l3`。回传 `VERIFIED DECODE`、`ROUTE 4`、`L3_SPLIT` 及 `REPORT`。每条试验固定其余实测分量，分别加入或撤回 L3 入层差、跨 attn0、dense0、attn1 的残差增量，以及最后 dense1 和合并的余项。先核对两端实测/参考排名、距 top‑12 的分差和父项双向换位，再读子项。分差是目标分数减去其余 895 个专家中的第 12 高分，正值表示稳居 top‑12，零值表示临界并列。子项残差向量相加可重建父项，单独干预带来的分数变化不能直接相加归因。

### 用已有 L3 采集做组合回放

```bash
python3 "$T/gpqa_router_replay.py" combinations --work "$D" --run "$D/route_detail_b6e363df5a61"
```

CPU 枚举五项的全部 32 个子集，在 prefill 加入组合差向量，在 decode 撤回相同向量，逐次重算 RMSNorm、softmax 和全部 896 个选择分数。`fp64` 与上轮参考一致；`endpoint_adjusted` 在归一化输出上加回同侧“实采输入减去该端点 FP64 参考”的固定向量，用于检查临界排名对端点误差的敏感性。后者只在原端点有实测输入，混合输入的真实设备误差仍未知。

`MINIMAL_570` 列出在两种参考中均使 570 加入后严格入选、撤回后严格落选，且没有满足同一条件的真子集的组合；多组可并存，并列不算严格跨界。终端另给出这些组合、入层差加最后 dense1/合并项、全部四个层内项的 `COMBINATION` 行。查看 570/784 距实际重算截点的带符号分差。完整结果含空集与五项全集，写到本次 RUN 下的 `router_combinations.json`。

## 离线定位 generic 的连续重复区间

```bash
P=/mnt/share/hanwlax/workspace/progress/longcat2_0
D="$P/activation_slices/gpqa_generic_2048_4096"
T=/mnt/share/hanwlax/workspace/sglang-ascend-ops-slices/scripts/longcat2_950dt
PRED="$P/gpqa/result_2026-11-29_16-42-33/predictions/LongCat2.0-FP8/gpqa_diamond_gpqa_diamond.jsonl"
python3 "$T/gpqa_loop_positions.py" --work "$D" --manifest "$P/gpqa_replay/serven.json" \
  --predictions "$PRED" --tokenizer /mnt/share/weight/LongCat-2.0-FP8-cut --out "$D/loop_positions"
```

按 manifest 的题目行和 prompt hash 取原预测，沿用 4096 对照的聊天模板和独立 assistant 字段编码方式，校验重建的前 4096 个 token。以首次连续 32 个空白分隔的 generic（忽略大小写）作为可重复测量的标记，更早的零星替词可以先于这个位置。用 fast tokenizer 的字符偏移找到第 1、第 32 个词首字母所在的 token，另取起点前 64 token。每个点报告输入末 token 和下一个目标 token 的零基位置。文件中的历史来自文本重编码；前 4096 的哈希核验不能证明后续 token 与原采样逐个一致。

从同一预测文件选第一个满足条件的独立对照：排除 manifest 的题目、目标位均在相同 assistant 字段、覆盖同一绝对位置、正常停止或缺少结束标记但有结尾 ANSWER、无 32 连续同词。对照的答案正确性未评分。若无合格对照，保留失败样本并报告 CONTROL none。脚本不连服务。两份 history 数组（对照存在时）可按 positions.json 的 target_position 截取后续固定前缀。
