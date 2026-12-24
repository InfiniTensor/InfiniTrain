# 本地实验记录

[技术报告](../strided_views.md) · [构建与复现](../../tools/stride_eval/README.md) · [数值诊断方法](reduction_control.md)

框架基线 `4503ea0`，参赛实测 `4d21f31`。设备为单张 RTX 5060 Laptop GPU。公开文件由本地日志和 Nsight Systems 的 SQLite 导出生成，删除了主机私有路径。数据包含较慢轮次、跳过项和超出参考限值的步骤。未运行正式模型、指定平台全量测试或多卡测试。

## 复核入口

在仓库根目录运行 `python3 tools/stride_eval/verify_evidence.py`，可在没有 GPU 的机器上复算两组训练、内核计数、诊断与算子中位数。[质量检查摘录](checks.txt) 保留静态检查、8 个分析工具测试和二进制核对结果。[runner 比较输出](runner_checks.txt) 同时列出模型目录、整目录以及全量配置预检结果。两份摘录以 `<home>`、`<workspace>` 和 `<repo>` 替换本地路径。

## 输出与数据字典

* [CPU 截图](cpu.png) 和 [CUDA 截图](cuda.png) 由独立的 Xvfb 虚拟显示器截取 xterm 终端，裁去显示器外围的黑边。窗口展示专项测试复跑的末 11 行、完整 CTest 日志和 XML 的摘要、两种 PyTorch 对照。可检索的同次输出见 [CPU 文本](cpu.txt) 与 [CUDA 文本](cuda.txt)。两种策略的额外复跑逐文件核对了首次结果。[correctness.json](correctness.json) 列明种子、误差、记录数和跳过数。
* [experiments.json](experiments.json) 记录两个形状的环境、参数、轮序、二进制摘要和汇总。[steps.csv](steps.csv) 保留 540 条计时及预热记录。`round_index` 和 `order_index` 从 0 开始。`update` 从 1 开始，含预热。统计速度时过滤 `warmup=1`，比较数值时保留。`reference` 和 `candidate` 使用同一个二进制，前者设置 `STRIDE_REFERENCE_ATTENTION=1`。
* [profile.json](profile.json) 按采样文件列出 NVTX 区间、筛选规则、传输记录和内核汇总。[kernels.csv](kernels.csv) 的每一行对应区间内一个内核短名，`movement` 与 `address_table` 独立标记。无 GPU 事件的优化版 `views` 区间在 JSON 中明确记零，CSV 中没有对应内核行。[feedback.csv](feedback.csv) 记录另一次单步采样，16 次显式连续化共写出 40 MiB 逻辑数据。
* [operators.csv](operators.csv) 有 16 轮、2 个版本、17 项操作共 544 个区间均值。每轮每项有 64 次预热与 1,024 次计时。对每个版本同一操作的 16 个均值取中位数。
* [runner.json](runner.json) 关联两次运行 ID、Git 提交、输入文件摘要及模型对应的 profile 文件名。[runner.csv](runner.csv) 为单卡合成模型入口的 80 条逐步记录。`_profile.log` 带采样开销，速度比较只使用另外两个正常模型文件的第 2 至 10 步。整目录 TPS 原始结果为 2/4，`local_scaled.log` 与 `test_summary.log` 各含 0 步，实际训练目录复核为 2/2。
* [diagnostics.json](diagnostics.json) 和 [diagnostic_loss.csv](diagnostic_loss.csv) 分别保留诊断配置、二进制摘要与十组附加数值实验共 720 个按轮次与更新序号配对的 Loss。诊断副本只用于精度归因。以下表格不比较它们的速度。

## 数值诊断

每个附加实验单独运行 3 轮，沿用 16 层训练探针。除 `fp32` 外均为 BF16。绝对容差参考仓库 `compare_loss.py` 的 FP32 1e-5、BF16 1e-2。默认版 6 轮的配对结果见 `steps.csv`。此处按每轮更新号配对，组内波动不是通过依据。

| 记录名 | 改动 | 最大绝对 Loss 差 | 超限配对 |
|---|---|---:|---:|
| review16 | 默认版本，6 轮 × 20 步 | 0.028827 | 7 / 120 |
| fp32 | 只切换为 FP32 | 0.000002384 | 0 / 60 |
| unique | 词表改为 5120，单步输入无重复 | 0.001410 | 0 / 60 |
| fixed | 固定词嵌入反向的 token 处理顺序 | 0.025053 | 7 / 60 |
| columns | 固定通道方向的广播梯度归约 | 0.012586 | 1 / 60 |
| rows | 固定行方向的广播梯度归约 | 0.018905 | 4 / 60 |
| both | 词嵌入与通道控制 | 0.019878 | 4 / 60 |
| rowembed | 词嵌入与行控制 | 0.014114 | 2 / 60 |
| rowcol | 行和通道两种控制同时启用 | 0 | 0 / 60 |
| allfixed | 再加词嵌入控制 | 0 | 0 / 60 |
| extended | 行和通道控制，3 轮 × 60 步 | 0 | 0 / 180 |

原版与参赛版分别在隔离副本中进行相同干预。行控制对应连续 FP32 的 `[B,T,D] × [B,T,1]`，通道控制对应 `[B,T,D] × [D]`。每个归约目的地用固定的 256 线程树求和，两者都出现在 RMSNorm 的组合运算中。词嵌入控制把反向并行轴切换到通道，各线程沿输入顺序遍历 token，仍使用原来的 atomicAdd 和数据类型。

单独控制一处时仍会看到差异。两类广播归约一同固定后，三种实现的 60 步打印值逐项相同。这个结果提示广播归约顺序值得优先排查。它只针对当前输入与记录精度。主性能表继续使用未经上述改动的原版和参赛版，保留默认 BF16 偏差。复现实验的代码片段见[诊断方法](reduction_control.md)。
