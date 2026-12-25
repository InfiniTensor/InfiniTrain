# Tensor View / Stride · InfiniTrain

**2026 秋季启元人工智能大赛 · 训练系统赛道**

**队名** hah　**队员** 冯柄志　**赛题** InfiniTrain 张量视图与步长机制

[设计与 PyTorch 行为对照](DESIGN.md) · [复现与验收方法](VALIDATION.md) · [按设备查看实验](experiments/README.md)

本次 PR 让切片、转置和广播共享存储。支持步长的算子直接读取视图。其他算子按需生成连续输入，分派器记录回退原因并处理可写参数。反向传播保留别名边界，优化器在写入前检查目标布局。

**中期进度**　R79 在一张 RTX PRO 6000 Blackwell 上跑完 32 项单卡训练。对照原版，29 项通过。GPT-2 的 3 个 BF16 配置仍有逐步 Loss 超差。Llama-3.2-1B BF16 在 B80、序列长 64 时，平均步时从 274.68 ms 降至 204.29 ms，指定搬运内核调用减少 96.13%。

## 代码审查入口

| 要核对的行为 | 实现 | 测试 |
| --- | --- | --- |
| 切片、重排、广播和共享存储的生命周期 | [视图](../../infini_train/src/tensor_views.cc) · [布局检查](../../infini_train/src/tensor_layout.cc) | [View / Copy](../../tests/tensor/test_tensor_views.cc) · [边界](../../tests/tensor/test_layout_bounds.cc) |
| 非连续输入、回退与写回 | [分派](../../infini_train/src/dispatcher.cc) · [复制](../../infini_train/src/tensor_copy.cc) | [核心算子](../../tests/tensor/test_strided_ops.cc) |
| 广播梯度、分支合并和更新 | [梯度累加](../../infini_train/src/autograd/accumulate.cc) · [优化器](../../infini_train/src/optimizer.cc) | [梯度](../../tests/tensor/test_view_gradients.cc) · [训练](../../tests/optimizer/test_view_training.cc) |

另有 188 项多卡配置未运行。LoRA 和 Mixtral 使用已登记摘要的导出文件，仍待核对赛方文件。各设备的历史结果按版本分开，未计入 R79。
