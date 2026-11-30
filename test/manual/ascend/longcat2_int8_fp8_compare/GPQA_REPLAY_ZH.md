# 950DT GPQA 循环重放

从绿区拉取客户端工具。可将同一个工具目录用于 INT8、FP8 两个服务。

```bash
cd /mnt/share/hanwlax/workspace/progress/longcat2_0
git clone --single-branch --branch longcat2.0-gpqa-stream-replay \
  https://github.com/hanwlax/sglang.git gpqa-replay-tools
git -C gpqa-replay-tools pull --ff-only
T="$PWD/gpqa-replay-tools/test/manual/ascend/longcat2_int8_fp8_compare"
python3 "$T/test_gpqa_stream_replay.py"
```

首次运行用原 87 题预测 JSONL 准备一次清单，已有的 seven.json 可直接复用。

```bash
find gpqa -type f -path '*/predictions/*' -name '*.jsonl' -exec wc -l {} +
PRED='/填写本轮预测文件的完整路径'
mkdir -p gpqa_replay
python3 "$T/replay_gpqa_loops.py" prepare "$PRED" gpqa_replay/seven.json
```

INT8 服务就绪后执行。切换到 FP8 服务时，把 variant 改成 fp8 再执行。

```bash
variant=int8
out="gpqa_replay/${variant}_$(date +%Y%m%d_%H%M%S)"
python3 "$T/replay_gpqa_loops.py" stream gpqa_replay/seven.json \
  --workers 2 --repeat-words 32 --out "$out"
cat "$out/summary.jsonl"
```

传入 `--case generic` 可以只测一道。两个 worker 独立推进，各自有空位就取下一题。
Chat 消息和选项直接取自原始记录，复用清单中的 prompt 哈希。采样请求保留
max_tokens=131072、temperature=1.0、top_p=0.95、top_k=-1、reasoning_effort=max。
诊断请求开启 stream、logprobs 和连续 usage。保留每题的请求和已收到的 SSE 原文。

检测按服务端 logprobs.content 中的输出 token 顺序处理 bytes，涵盖推理和最终答案。
以 ASCII 空白为词界，大小写及标点敏感。连续 32 个完整相同词即命中，可以跨 token
和 SSE 分块。起点是首个重复词第一个非空白字节所属的输出 token，编号从 1 开始。
detected_at_token 是确认达到阈值的 token，可能包含下一词前的空格。
observed_tokens 包含触发分块中已收到的所有 token。它与服务端实际执行总量可能不同。

命中时向同一服务的 /abort_request 提交该请求的唯一 RID，随后关闭流。summary 中
status=loop_cutoff、finish_reason=null、abort_http=200 表示客户端触发提前停止且
服务端已接收取消请求。自然结束时记录服务端的 stop 或 length。传输错误、
token 覆盖异常和取消失败会标记 error，进程最终返回非零。SSE 原文可用于离线检查。
此实验衡量固定阈值下的复现情况；提前停止的样本没有自然结束答案，不能用于正式计分。
