# 学术诚信与原创性声明 (Honor Code)

本人及本参赛团队郑重承诺，在 **2026 秋季启元人工智能大赛 — 训练系统赛道（赛题 2：InfiniTrain 小型视觉模型训练支持）** 中所提交的代码、测试脚本、实验数据与技术报告均严格遵守大赛规则与学术诚信要求：

1. **原创实现**：所有新增的视觉算子（`Conv2d`、`BatchNorm2d`、`ReLU`、`ReLU6`、`MaxPool2d`、`AdaptiveAvgPool2d`、`Flatten`）的 Autograd、Module、Functional、CPU Kernel 与 CUDA Kernel（含自研 `im2col+GEMM`、零拷贝 1×1 卷积、零原子操作 Depthwise 卷积与 Naive 消融基线），以及框架层改造（`Module` 递归 `train/eval` 与 `NamedBuffers`、`SGD` 动量与权重衰减、`Checkpoint` 泛化）与 CIFAR-10 ResNet-18 / MobileNetV2 端到端训练系统，均为本团队基于 `InfiniTensor/InfiniTrain` 官方主干独立设计与实现。
2. **第三方库如实披露**：按照赛题要求，我们在 `REFERENCE.md` 与技术报告中完整、透明地披露了所调用的底层加速库（NVIDIA cuDNN、cuBLAS、NCCL、Eigen、CUB）与对标参考框架（PyTorch 2.6.0），未隐瞒任何外部依赖。
3. **实验数据真实可复现**：报告中呈现的所有单元测试、PyTorch 数值对齐、20-epoch CIFAR-10 精度曲线、Checkpoint 断点续训、RTX 5090 单卡吞吐/显存基准、Kernel 消融实验及 2-GPU RTX 5090 DDP 实测数据均来自真实运行日志，未进行任何篡改或伪造，并提供了可一键复现的脚本与命令行参数。
4. **未抄袭他人成果**：未抄袭、搬运其他参赛队伍的代码或报告。

- **小组名称 / 队长**：`Jinkey` / 汪景琦（杭州电子科技大学）
- **赛题号**：`T2-2-2`
- **GitHub ID**：`wjq0825`
- **参赛平台账号**：`Jinkey`
- **日期**：2026 年 12 月 5 日
