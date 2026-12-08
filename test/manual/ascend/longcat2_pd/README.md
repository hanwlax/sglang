# LongCat-2.0 裁层 PD 功能验证

本分支保存 2026-11-24 蓝区 A3 实测所用代码和启动脚本。
基线为 c0e9d9a0cc6b1a37e41677faf0c961fedc668af7，
ngram_embedding_manager.py 补入 0378c1ee5f 的 PREBUILT token table 初始化方法。
当前脚本关闭 overlap，沿用同步 admission 路径。

## 启动

将本目录的 run.sh、run_pd.sh、prepare_pd.py、wait_pd_ready.py 和 prebuilt_seed.txt
复制到目标机器的 /home/hanwlax/workspace/progress/longcat2.0/。
默认容器为 hanwlax-longcat2.0，可用 CONTAINER 覆盖。

宿主机执行：

~~~bash
cd /home/hanwlax/workspace/progress/longcat2.0
./run.sh --dry-run
~~~

单机执行 TOPOLOGY=single ./run.sh，P 使用逻辑 NPU 0-7，D 使用 8-15，各 TP8。
双机在 212、216 分别执行 ./run.sh，自动配置 212 为 P+router、216 为 D，各 TP16。
router 地址为 P 机的 10180 端口。P/D HTTP 分别使用 10181/10182，bootstrap 使用 18998。

默认源仓库为 /home/hanwlax/workspace/sglang，可用 SGLANG_SOURCE_ROOT 覆盖。
该仓库须包含基线提交 c0e9d9a0cc。prepare_pd.py 从该提交导出冻结 Python 源码，
补入本目录的 PREBUILT 方法，在脚本目录创建 runtime_pd，并记录 receipt.json。
启动时将 runtime_pd/python 加到 CANN 环境提供的 PYTHONPATH 前面。

默认源权重为 /home/l00951279/longcat2/LongCat-2.0-INT8-part，可用 MODEL_SOURCE 覆盖。
模型视图 model_cut2 通过软链接引用原分片，设置 num_layers/num_hidden_layers=2，
将 routed_scaling_factor 规范为浮点数。
使用 compressed-tensors INT8、BF16 KV、PP1/DP1/EP1、2048 上下文、并发2，
chunked prefill=512，max total tokens=4096。Radix、overlap 和图关闭。
NEXTN 开关为 ENABLE_NEXTN=1，topk=1。双机两端须使用一致配置。

ASCEND_MF_STORE_URL 默认 tcp://$P_IP:24670，两端共享。传输后端 ascend，默认 SDMA。
需要安装 memfabric_hybrid。脚本保留 CANN 的 acl Python 路径。
启动前检查本地端口，等待 P/D /health 均为200后启动router，并在router健康后报告就绪。
等待时监测本地worker退出，超时9000秒。启动日志位于脚本目录 logs/。

## 已验证范围

2026-11-24，212单机A3、两层、P/D各TP8、PP1，CT INT8与BF16 KV、普通decode。
基础功能7个请求全部完成，覆盖长短请求切换、601/1101-token分块输入和并发2。

传输内容另测8个请求，输入1/127/128/129/513/1101 tokens，
以及并发2的65/701 tokens。全部8个TP rank共64对请求样本，
4个attention层的压缩KV、RoPE K、indexer K共768对组件，
有效token区和完整传输页逐字节一致。
所有64对样本的两端物理页号不同，prompt IDs和下一token等元数据一致。
此次配置未分配独立index scale buffer。

VALIDATION.json 保存汇总。原始CPU张量、逐组件SHA256及完整报告位于212：
/home/hanwlax/workspace/progress/longcat2.0/logs/pd_transfer_content_20261124_205641/

临时采集探针已撤除。双机、NEXTN、radix及其他KV dtype尚待各自设备验证。
裁层测试验证运行功能与传输内容，完整模型精度需另行验证。
