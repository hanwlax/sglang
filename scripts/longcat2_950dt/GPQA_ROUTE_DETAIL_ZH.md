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
