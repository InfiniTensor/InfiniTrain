# `5af886d` 单卡 CUDA 旧模型回归

2026 年 12 月 8 日 22:48（北京时间），复用 `5af886d14c5d6935dc877fb96bfa4baf5a349272` 的 CUDA/NCCL 全量构建，在单张 RTX 6000D 上运行原 `run_legacy_cuda.sh`。原入口和外层控制器均退出 0。四个 ELF 各含 29 个 `sm_120` cubin，依赖解析和运行前后的文件摘要均一致。两组源清单分别核对 447 个跟踪文件、4 个 Git link 和 2,204 个依赖文件。[独立核验回执](verification.json) · [候选 CUDA 构建](../cuda-sm120-independent-review.json)

| 用例 | CUDA 实测 | 原始记录 |
| --- | --- | --- |
| GPT-2 | 训练两步，loss 为 3.506370、3.434042 | [日志](result/gpt2.log) |
| LLaMA3 | 训练两步，loss 为 11.796403、11.773731 | [日志](result/llama3.log) |
| MNIST | 训练一轮，评估 10,000 张，正确 5,822 张 | [日志](result/mnist.log) |
| Transformer | 19 项通过、2 项跳过、0 项失败。`GPT2Model` 和 `LLaMA3Model` 均实际通过 | [XML](result/transformer.xml) · [日志](result/transformer.log) |

两项跳过为 `TopKTorchInterface` 和 `TopKRouterNormalization`。与冻结 `conv-batch` 的 CUDA 结果相比，21 个测试名称和终态逐项一致，`metrics.json` 的字节相同。对比覆盖评分器记录的训练 loss、MNIST 正确数及测试终态。[候选评分](result/metrics.json) · [冻结 CUDA 评分](../../conv-batch-review/runs/conv-batch/accept/legacy/metrics.json)

原入口使用八个冻结输入。GPT-2 和 LLaMA3 使用各自的微型权重和 token 夹具，MNIST 使用完整数据。运行时探针实际识别到一张 `sm_120` GPU。CPU 亲和性限制为两核，调度优先级为 `nice 15`，数值库线程上限为 2。控制器墙钟 13.196 秒，设备探针与原回归入口合计可见 GPU 4.500 秒。多卡 ContextParallel 用例留待对应环境复验。[输入摘要核对](result/inputs.log) · [独立退出码](result/exits.tsv) · [控制器回执](controller.terminal.json)

## 离线复核

用 `SHA256SUMS` 核对本目录的文件。将 `result/` 下的 `transformer.xml`、`gpt2.log`、`llama3.log`、`mnist.log` 复制到空目录，运行 `python -I -B verify_legacy_outputs.py <空目录路径>`。它会复算并在该目录写出 `metrics.json`。本地复跑退出 0，忽略 Windows 换行转换后与原评分文件逐字节一致。`provenance.json` 记录远端原件和团队副本的摘要。重跑模型需准备原构建、CUDA 运行库和冻结输入包。
