# 当前候选 CPU 旧模型回归补跑

2026 年 12 月 8 日 20:16（北京时间），在获准 Linux CPU 环境复用 `5af886d14c5d6935dc877fb96bfa4baf5a349272` 的四个已构建二进制。GPT-2、LLaMA3、MNIST 与 Transformer CPU 测试进程均退出 0。输入为已冻结的旧模型夹具，八个文件在运行前后均按 SHA-256 核对。[运行回执](result/receipt.json) · [命令与超时](result/commands.json) · [环境](result/environment.json)

| 执行 | 实测结果 | 原始输出 |
| --- | --- | --- |
| GPT-2 | 训练 2 步；loss 为 3.506370、3.434046 | [日志](result/gpt2.log) |
| LLaMA3 | 训练 2 步；loss 为 11.796264、11.773490 | [日志](result/llama3.log) |
| MNIST | 训练 1 轮，评估 10,000 张，正确 5,822 张，准确率 58.22% | [日志](result/mnist.log) |
| Transformer CPU 测试 | 9 项通过、12 项跳过、0 项失败 | [GoogleTest XML](result/transformer.xml) · [日志](result/transformer.log) |

两模型的两步 loss 与此前保存的 CPU 日志在打印精度内一致。Transformer 的 21 项与本候选此前的 CTest 按测试名称逐一配对，状态全部相同。[配对记录](transformer-ctest-pairs.json) · [原 CTest JUnit](../cpu-recheck/ctest-junit.xml)

本轮还调用了原 `verify_legacy_outputs.py`，它按 CUDA 验收设计，要求 Transformer 测试中的 `GPT2Model` 和 `LLaMA3Model` 实际执行。两项在 CPU 测试中按源码跳过，因此该核验器**退出 1**；其原始日志和结果予以保留。GPT-2 和 LLaMA3 的独立 CPU 训练进程确实各完成两步，但不能由此声称上述两个 GPU 单测已执行。外层控制进程的退出码未捕获。[原核验器](verify_legacy_outputs.py) · [退出原因](result/verify.log) · [原核验器产物](result/metrics.json)

四个程序的摘要、两个原构建源码清单和原 CTest JUnit 在补跑前后相同。此补跑不改变原完整 CTest 的 325 通过、21 跳过、0 失败。CUDA 回归仍以对应 GPU 版本和实机记录为准。[二进制及原 CTest 回执](../cpu-recheck/elf-and-versions.json) · [补跑独立核验](verification.json)

在本目录运行 `python -I -B verify.py`，可检查文件清单、二进制来源回执、测试 XML 与日志。文件清单不包含自身；导出清单分别记录远端原件和脱敏副本的摘要。运行目录和账号路径在团队副本中替换为 `$RUN` 与 `$OLD_RUN`。[文件清单](SHA256SUMS) · [导出清单](export-manifest.json)
