# 950DT 单机（Ascend Ops）LongCat-2.0 FP8 vs CPU FP32 精度验证指南

本分支 **`longcat2.0-ascend-ops-cpu-verify`** 基于 `mine/longcat2.0-ascend-ops`（`caa0e1ba9303`），提供两条单机验证路线，均使用**同一份 `LongCat-2.0-FP8` 权重**在 CPU 上按 `block_quant_dequant` 复算 **FP32 精确参考** 与 **模拟 `1x128` 动态块量化 FP8 参考**：

- **路线 1（推荐优先）**：单机 8 卡起 **8 层**真实 SGLang（`--moe-a2a-backend ascend_ops`、TP8/EP8、NEXTN、MC2 `copy_expert_num=128`），喂 `#71 (generic)` / `#76 (glu)` 崩溃前真实 ~8k 长前缀，抓取 prefill + verify/decode 各子模块输入输出与逻辑 KV Cache，离线逐子模块对 CPU FP32 参考，并可对照 Eager vs ACLGraph 与 `G-B FP8` vs `MXFP8`。
- **路线 2（单机扫全 38 层）**：单卡流式加载全 38 层（每次驻留 1 层，专家按 chunk 流式执行，显存 < 8 GB），把真实长前缀依次跑通 `L0..L37`，每层在末尾 token 上对 CPU FP32 参考并输出激活 `rms / absmax` 与最终 `lm_head` top-10 logits。

所有采集产物与报告默认存放在大空间目录：
`/mnt/share/hanwlax/workspace/progress/longcat2_0/cpu_verify/`

---

## 0. 拉取分支与 CPU 自检

```bash
cd /mnt/share/hanwlax/workspace/sglang
git fetch mine longcat2.0-ascend-ops-cpu-verify
git checkout -B longcat2.0-ascend-ops-cpu-verify mine/longcat2.0-ascend-ops-cpu-verify

python3 scripts/longcat2_950dt/verify_cpu_ref.py --cpu-selftest
python3 scripts/longcat2_950dt/verify_38layer_stream.py --cpu-selftest
```

---

### 权重迁移与裁层软链接

当前完整模型与裁层模型都位于 `/mnt/share/hanwlax/weights`。第 71 题回放会把归档中的旧权重根目录映射到新根目录，报告和 token 历史仍从原实验目录读取。

```bash
python3 scripts/longcat2_950dt/repair_cut_symlinks.py
python3 scripts/longcat2_950dt/repair_cut_symlinks.py --apply
```

默认检查根目录下名称带 cut 标记的模型。也可在命令末尾列出具体目录名。脚本按旧目标在权重目录中的相对位置寻找新目标，找到后以相对软链接替换。缺失或无法映射的目标显示为 `UNRESOLVED` 并返回非零状态。

## 1. 路线 1：单机 8 卡裁 8 层真 SGLang（`ascend_ops`）vs CPU FP32

### 1.1 终端 A：启动 8 层 Eager 采集服务（对齐你的 `LongCat-2.0-FP8-cut` + `ascend_ops` 配置）

```bash
cd /mnt/share/hanwlax/workspace/sglang
OUT_ROOT=/mnt/share/hanwlax/workspace/progress/longcat2_0/cpu_verify
mkdir -p "$OUT_ROOT"
rm -rf "$OUT_ROOT/capture_8layer"

MODEL_PATH=/mnt/share/hanwlax/weights/LongCat-2.0-FP8-cut \
GRAPH_MODE=eager \
ENABLE_NEXTN=0 \
OUT_ROOT="$OUT_ROOT" \
CAPTURE_DIR="$OUT_ROOT/capture_8layer" \
CAPTURE_MIN_SEQ_LEN=7000 \
CAPTURE_MAX_STEPS=8 \
bash scripts/longcat2_950dt/launch_2layer_ascend_ops.sh
```

> 说明：`CAPTURE_MIN_SEQ_LEN=7000` 会跳过 warmup 和前序 chunk，只在长序列末尾 prefill chunk（`alltoallv` + `zero_experts`）与随后几步 decode（`MC2 copy_expert_num=128`）落盘；8 层每步约 180 MB，均写入 `$OUT_ROOT/capture_8layer`。如需同时验证 NEXTN，传入 `ENABLE_NEXTN=1` 即可。

### 1.2 终端 B：喂 `#71 (generic)` 崩溃前真实 ~8k 前缀并运行 CPU FP32 逐子模块校验

```bash
cd /mnt/share/hanwlax/workspace/sglang
OUT_ROOT=/mnt/share/hanwlax/workspace/progress/longcat2_0/cpu_verify
PRED=/mnt/share/hanwlax/workspace/progress/longcat2_0/gpqa/result_2026-11-29_16-42-33/predictions/LongCat2.0-FP8/gpqa_diamond_gpqa_diamond.jsonl

python3 scripts/longcat2_950dt/send_long_prompt.py \
  --model-path /mnt/share/hanwlax/weights/LongCat-2.0-FP8-cut \
  --pred-jsonl "$PRED" \
  --case-word generic \
  --max-prompt-tokens 8192 \
  --max-new-tokens 8 \
  --out "$OUT_ROOT/longcat2_8layer_eager.json"

python3 scripts/longcat2_950dt/verify_cpu_ref.py \
  --model-path /mnt/share/hanwlax/weights/LongCat-2.0-FP8-cut \
  --capture-dir "$OUT_ROOT/capture_8layer" \
  2>&1 | tee "$OUT_ROOT/verify_8layer_cpu_ref.log"
```

### 1.3 可选：ACLGraph vs Eager 逐 token 对照（同一 8k 前缀）

停掉 Eager 服务，改用 `GRAPH_MODE=graph` 重启，再用完全相同的命令发同一请求并对比：

```bash
MODEL_PATH=/mnt/share/hanwlax/weights/LongCat-2.0-FP8-cut GRAPH_MODE=graph ENABLE_NEXTN=0 \
bash scripts/longcat2_950dt/launch_2layer_ascend_ops.sh

# 另一终端：
OUT_ROOT=/mnt/share/hanwlax/workspace/progress/longcat2_0/cpu_verify
PRED=/mnt/share/hanwlax/workspace/progress/longcat2_0/gpqa/result_2026-11-29_16-42-33/predictions/LongCat2.0-FP8/gpqa_diamond_gpqa_diamond.jsonl

python3 scripts/longcat2_950dt/send_long_prompt.py \
  --model-path /mnt/share/hanwlax/weights/LongCat-2.0-FP8-cut \
  --pred-jsonl "$PRED" \
  --case-word generic \
  --max-prompt-tokens 8192 \
  --max-new-tokens 8 \
  --out "$OUT_ROOT/longcat2_8layer_graph.json"

python3 scripts/longcat2_950dt/send_long_prompt.py \
  --model-path /mnt/share/hanwlax/weights/LongCat-2.0-FP8-cut \
  --compare "$OUT_ROOT/longcat2_8layer_eager.json" "$OUT_ROOT/longcat2_8layer_graph.json"
```

> 若想顺手对比原生 G-B FP8 与 MXFP8，只需启动时加 `SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8=1` 重跑 1.1–1.2 即可。

---

## 2. 路线 2：单卡流式扫描全 38 层（0..37）NPU vs CPU FP32

仅占 1 张卡（显存 < 8 GB），直接把 `#71 (generic)` 崩溃前长前缀推过全部 38 层：

```bash
cd /mnt/share/hanwlax/workspace/sglang
OUT_ROOT=/mnt/share/hanwlax/workspace/progress/longcat2_0/cpu_verify
mkdir -p "$OUT_ROOT"
PRED=/mnt/share/hanwlax/workspace/progress/longcat2_0/gpqa/result_2026-11-29_16-42-33/predictions/LongCat2.0-FP8/gpqa_diamond_gpqa_diamond.jsonl

python3 scripts/longcat2_950dt/verify_38layer_stream.py \
  --model-path /mnt/share/hanwlax/weights/LongCat-2.0-FP8 \
  --device 0 \
  --pred-jsonl "$PRED" \
  --case-word generic \
  --max-tokens 4096 \
  --tail-tokens 2 \
  --expert-chunk 64 \
  --report-out "$OUT_ROOT/longcat2_38layer_report.json" \
  2>&1 | tee "$OUT_ROOT/verify_38layer_stream.log"
```

> 先用 `--max-tokens 4096` 快速跑通全 38 层，如需直接测 8k 跨 YaRN 边界可改为 `--max-tokens 8192`。

---

## 3. 结果判读

- 每个子模块同时打印 `fp32_rel`（对纯 FP32 参考的相对 L2）与 `sim_fp8_rel`（对模拟 `1x128` 动态 E4M3 激活参考的相对 L2）：
  - `sim_fp8_rel < 0.015` 且 `indexer min_overlap >= 0.98`、`missing_local == 0`：正常 BF16/FP8 舍入误差，**无 NPU 算子/运行时 bug**；
  - `sim_fp8_rel >= 0.03` 或 `missing_local > 0` 或 `moe.total (AscendOps+GMM)` 明显偏大：直接定位到对应子模块/层的问题。
