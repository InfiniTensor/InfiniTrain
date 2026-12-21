# 2026 秋季训练系统赛道 T2-2-2 中期报告

## 1. 报告信息

| 项目 | 内容 |
| --- | --- |
| 赛题 | T2-2-2 InfiniTrain 视觉模型训练支持 |
| 参赛者 | 于鸿伟 |
| GitHub ID | `hongwei-2026` |
| 提交分支 | `2026-fall-hongwei-2026-T2-2-2` |
| 仓库 | <https://github.com/hongwei-2026/InfiniTrain> |
| 基线提交 | `9df8a0c` |
| 代码与验收基线提交 | `887a271` |
| 报告日期 | 2026-12-21 |
| 当前阶段 | 基础算子、模型、数据管线、训练闭环、checkpoint、精度与单卡性能验收已完成 |

## 2. 阶段结论

本阶段已为 InfiniTrain 建立 CIFAR-10 视觉模型的端到端训练能力，完成 ResNet18 与 MobileNetV2 两种模型、普通卷积与 depthwise/grouped convolution、BatchNorm2d、ReLU/ReLU6、全局平均池化、SGD momentum/weight decay、数据增强、训练与评测状态切换、模型与优化器 checkpoint。

在单张 RTX 5090 32 GB 上，以 batch size 128、20 epoch 和统一数据管线实测：

- ResNet18 最终测试准确率 **91.62%**，最终测试 loss **0.262754**，训练 loss **0.091362**，第 20 轮耗时 12.29 秒，训练吞吐 **4,067 samples/s**。
- MobileNetV2 最终测试准确率 **87.50%**，最终测试 loss **0.371760**，训练 loss **0.302905**，第 20 轮耗时 28.18 秒，训练吞吐约 **1,774 samples/s**。
- 两种模型均超过当前 80% 精度验收门槛。
- 模块、优化器和 checkpoint 的 CPU/CUDA 六套回归合计 **148/148 通过**。
- MobileNetV2 已保存完整 `epoch_020` checkpoint，路径为 `/data/checkpoints/mobilenetv2-20e/epoch_020`。

所有正式报告数据均为单卡实测。本阶段没有将未验证的 DDP 或双卡加速比写入结果。

## 3. 赛题与硬件依据

训练系统赛道公开页面中，视觉模型训练支持为第二个赛题，奖金 30,000 元。

![训练系统赛道赛题列表](assets/competition-task-list.png)

图 1 训练系统赛道赛题列表截图。

实验使用 RTX 5090 32 GB 云实例。虽然机器可配置两张卡，本报告中的模型精度与吞吐均来自单卡训练，避免把卡数资源与实际测量口径混淆。

![RTX 5090 云实例配置](assets/rtx5090-cloud-instance.png)

图 2 RTX 5090 32 GB 云实例配置截图。

## 4. 验收环境

| 项目 | 配置 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5090 |
| 显存 | 32 GB |
| CUDA 架构 | Blackwell SM 120 |
| 驱动 | 610.43.02 |
| CUDA Toolkit | 12.8.61 |
| cuDNN | 9.7.0 |
| NCCL | 2.27.3，可用于后续多卡验证 |
| 编译器 | GCC/G++ 13.3 |
| 构建工具 | CMake 3.31.4、Ninja |
| 构建类型 | Release |
| 数据集 | CIFAR-10 binary |
| 数据集 MD5 | `c32a1d4ab5d03f1284b67883e8d87530` |

## 5. 目标与问题分析

### 5.1 训练闭环目标

本赛题不仅需要模型定义，还需要从数据加载到最终 checkpoint 的完整训练闭环：

1. 读取并验证 CIFAR-10 官方 binary 数据。
2. 完成训练所需的前向和反向算子。
3. 构建 ResNet18 与 MobileNetV2，并支持 Train/Eval 状态。
4. 实现 SGD momentum 与 weight decay。
5. 完成训练、测试、日志、恢复与评测入口。
6. 在 CUDA 硬件上验证准确率、吞吐和回归稳定性。

### 5.2 主要技术缺口

上游基线缺少视觉训练所需的 Conv2d 模块与梯度、BatchNorm2d 训练/评测分支、ReLU6、全局平均池化、视觉模型、CIFAR-10 数据入口以及 SGD momentum checkpoint。MobileNetV2 还要求 depthwise convolution 和 ReLU6，不能只实现普通卷积后宣称支持。

### 5.3 工程风险

- cuDNN 前向可运行并不代表权重、输入和 bias 梯度均正确。
- BatchNorm2d 的 running mean/variance 必须在 Train 与 Eval 间保持语义一致。
- `no_grad` 推理路径若缺少输入梯度元数据，可能在自定义 Autograd Function 中越界。
- checkpoint 只保存模型参数不足以无缝恢复带 momentum 的 SGD。
- 训练准确率需要可复现的数据增强、shuffle、学习率计划和随机种子。

## 6. 整体方案

```mermaid
flowchart LR
    A[CIFAR-10 binary files] --> B[Deterministic shuffle and augmentation]
    B --> C[Normalized NCHW batches]
    C --> D{Model selection}
    D --> E[ResNet18]
    D --> F[MobileNetV2]
    E --> G[Cross entropy loss]
    F --> G
    G --> H[Autograd backward]
    H --> I[SGD momentum and weight decay]
    I --> J[Epoch evaluation]
    J --> K[Model optimizer and trainer checkpoint]
    K --> L[Resume or eval only]
```

图 3 CIFAR-10 视觉模型训练闭环。

方案遵循“先算子正确、再模型前向、再单步训练、最后完整精度”的顺序。CPU 实现用于参考与硬件无关回归，CUDA 实现承担性能目标；两条路径共享相同的 Module 与 Autograd 接口。

## 7. 核心实现

代码实现部分相对上游共修改 **36 个文件**，新增 2,150 行、删除 34 行；统计排除了报告、声明和图片资源。

### 7.1 Conv2d

`Conv2d` 支持 stride、padding、dilation、groups 与可选 bias。CPU 使用 float32 参考实现，CUDA 使用 cuDNN，覆盖：

- 前向卷积；
- 输入梯度；
- 权重梯度；
- bias 梯度；
- 普通卷积；
- grouped convolution；
- MobileNetV2 所需的 depthwise convolution。

### 7.2 BatchNorm2d

BatchNorm2d 支持 affine 参数、running mean/variance、训练与评测分支。训练阶段使用 batch 统计量，并用无偏方差更新 running variance；评测阶段使用已积累的运行统计量，确保结果不依赖当前 batch。

### 7.3 激活与池化

- `ReLU`：CPU/CUDA 前向与反向。
- `ReLU6`：按 `[0,6]` 截断，满足 MobileNetV2 标准结构。
- `GlobalAvgPool2d`：将 NCHW 特征图在空间维归约为 NC，为分类器提供固定长度特征。

### 7.4 Module 状态

`Module::Train()` 与 `Module::Eval()` 递归传播到子模块，使 BatchNorm2d 等状态相关层在训练和测试阶段执行正确分支。

### 7.5 SGD 与 checkpoint

SGD 新增 momentum、weight decay 与命名 velocity 状态。checkpoint planner 复用模型参数的分片元数据保存 `sgd.velocity.<parameter>`，并同时保存 TrainerState，从而恢复 global step、已消费样本和优化器动量。

checkpoint 冒烟验证从 global step 1 恢复，恢复后的首步 loss 从保存前的 2.416728 降至 2.179569；模型参数、SGD velocity 与 TrainerState 均成功加载。

### 7.6 数据管线

数据加载器读取官方 `data_batch_1.bin` 至 `data_batch_5.bin` 和 `test_batch.bin`，并检查文件大小和记录完整性。

| 处理 | 配置 |
| --- | --- |
| 输入尺寸 | 3 × 32 × 32 |
| 训练样本 | 50,000 |
| 测试样本 | 10,000 |
| 归一化 mean | `(0.4914, 0.4822, 0.4465)` |
| 归一化 std | `(0.2470, 0.2435, 0.2616)` |
| 随机裁剪 | padding 4，超出区域补 0 |
| 随机翻转 | 水平翻转，概率 0.5 |
| shuffle | 由 seed 与 epoch 决定 |
| 默认 seed | 42 |

每个样本的增强随机数由 seed、epoch 与样本编号共同生成，因此同一配置可复现，同时不同 epoch 仍能得到不同增强。

### 7.7 ResNet18

ResNet18 使用适配 CIFAR-10 的 3×3、stride 1 stem，不使用 ImageNet 版本的 7×7 stride 2 与 max-pool。四个 stage 的通道与 block 数分别为 64×2、128×2、256×2、512×2，后接全局平均池化与 10 类线性分类器。

### 7.8 MobileNetV2

MobileNetV2 使用 CIFAR stem 和 InvertedResidual。每个 inverted residual 包含可选 1×1 expansion、3×3 depthwise、1×1 projection，并在 stride 1 且输入输出通道一致时使用残差。

| expand ratio | 输出通道 | 重复次数 | 首块 stride |
| ---: | ---: | ---: | ---: |
| 1 | 16 | 1 | 1 |
| 6 | 24 | 2 | 1 |
| 6 | 32 | 3 | 2 |
| 6 | 64 | 4 | 2 |
| 6 | 96 | 3 | 1 |
| 6 | 160 | 3 | 2 |
| 6 | 320 | 1 | 1 |

末端使用 1×1 卷积升至 1280 通道、ReLU6、全局平均池化和 10 类线性分类器。

### 7.9 通用稳定性修复

`no_grad` 推理时为自定义 Autograd Function 初始化全 false 的输入梯度元数据，避免卷积评测阶段访问空向量。构建系统允许 `CMAKE_CUDA_ARCHITECTURES` 覆盖默认架构列表，使 Blackwell 环境能够显式生成 SM 120 代码。

## 8. 训练配置

| 参数 | ResNet18 | MobileNetV2 |
| --- | ---: | ---: |
| device | CUDA | CUDA |
| GPU 数量 | 1 | 1 |
| batch size | 128 | 128 |
| epochs | 20 | 20 |
| 初始 learning rate | 0.1 | 0.1 |
| momentum | 0.9 | 0.9 |
| weight decay | 5e-4 | 5e-4 |
| LR schedule | cosine | cosine |
| augmentation | 随机裁剪 + 水平翻转 | 随机裁剪 + 水平翻转 |
| seed | 42 | 42 |
| loss | CrossEntropyLoss | CrossEntropyLoss |

吞吐统计覆盖数据读取、增强、前向、反向和 SGD 更新，不包含每轮结束后的测试集评测和 checkpoint 写入。

## 9. 正确性与回归验证

### 9.1 分层验证路径

1. Conv2d CPU/CUDA 前向与反向。
2. ReLU/ReLU6 CPU/CUDA 前向与反向。
3. BatchNorm2d CPU/CUDA Train/Eval。
4. ResNet18 与 MobileNetV2 CPU/CUDA 输出 shape。
5. SGD momentum + weight decay。
6. SGD velocity checkpoint 保存、分片与恢复。
7. CUDA 单步训练、评测、保存和恢复。
8. 两种模型完整 20 epoch 训练。

### 9.2 六套最终回归

| 测试二进制 | 通过数 | 失败数 |
| --- | ---: | ---: |
| `test_module_cpu` | 10 | 0 |
| `test_module_cuda` | 10 | 0 |
| `test_optimizer_cpu` | 27 | 0 |
| `test_optimizer_cuda` | 27 | 0 |
| `test_checkpoint_cpu` | 37 | 0 |
| `test_checkpoint_cuda` | 37 | 0 |
| **合计** | **148** | **0** |

![CPU 与 CUDA 回归日志证据](assets/cifar-regression-evidence.png)

图 4 Windows Terminal 真实截图：在提交 3260f15 上重新编译并实跑六套模块、优化器与 checkpoint 测试。

checkpoint 测试过程中出现 GoogleTest 关于多线程 death test 使用 `fork()` 的警告，但所有测试均完成并通过，没有超时或失败。

## 10. 训练结果

| 证据 | 原始来源 |
| --- | --- |
| ResNet18 完整训练日志 | `/data/cifar-resnet18-20e.log` |
| MobileNetV2 完整训练日志 | `/data/cifar-mobilenetv2-20e.log` |
| ResNet18 最终 checkpoint | `/data/checkpoints/resnet18-20e/epoch_020` |
| MobileNetV2 最终 checkpoint | `/data/checkpoints/mobilenetv2-20e/epoch_020` |
| CPU/CUDA 回归 | 六个 GoogleTest 二进制的 `--gtest_brief=1` 输出 |

### 10.1 模型结果汇总

| 模型 | 最终测试准确率 | 最终测试 loss | 第 20 轮训练 loss | 单轮训练时间 | 训练吞吐 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet18 | **91.62%** | **0.262754** | **0.091362** | 12.29 s | **4,067 samples/s** |
| MobileNetV2 | **87.50%** | **0.371760** | **0.302905** | 28.18 s | **1,774 samples/s** |

![模型精度与吞吐对比](assets/model-results-comparison.png)

图 5 ResNet18 与 MobileNetV2 在单张 RTX 5090 上的 20 epoch 结果。

![两种模型第 20 轮训练日志证据](assets/cifar-final-log-evidence.png)

图 6 Windows Terminal 真实截图：两种模型完整训练日志中的第 20 轮 loss、准确率、吞吐和 checkpoint 路径。

### 10.2 ResNet18 结果

ResNet18 在第 9 epoch 达到 81.84%，首次超过 80% 门槛；第 20 epoch 达到 91.62%。最终训练 loss 为 0.091362，测试 loss 为 0.262754，单轮训练时间 12.29 秒，吞吐 4,067 samples/s。

### 10.3 MobileNetV2 后 8 轮结果

| Epoch | Train loss | Test loss | Test accuracy | Epoch time | Throughput |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 13 | 0.576527 | 0.645653 | 78.16% | 28.11 s | 1,779 samples/s |
| 14 | 0.538818 | 0.573904 | 80.67% | 28.18 s | 1,774 samples/s |
| 15 | 0.485915 | 0.526715 | 82.38% | 28.06 s | 1,782 samples/s |
| 16 | 0.440679 | 0.454015 | 84.28% | 28.11 s | 1,778 samples/s |
| 17 | 0.390159 | 0.426693 | 85.69% | 28.17 s | 1,775 samples/s |
| 18 | 0.349960 | 0.400328 | 86.66% | 28.18 s | 1,774 samples/s |
| 19 | 0.321938 | 0.380107 | 87.20% | 28.17 s | 1,775 samples/s |
| 20 | 0.302905 | 0.371760 | **87.50%** | 28.18 s | 1,774 samples/s |

![MobileNetV2 准确率曲线](assets/mobilenetv2-accuracy-curve.png)

图 7 MobileNetV2 第 13 至 20 epoch 的测试准确率。

第 14 epoch 首次超过 80%，之后准确率连续提升至 87.50%，同时 test loss 从第 15 epoch 的 0.526715 下降到第 20 epoch 的 0.371760。

### 10.4 第 20 轮日志摘要

```text
epoch 20/20 | train loss 0.302905 | 28.18s | 1774 samples/s
evaluation | samples 10000 | loss 0.371760 | accuracy 87.50%
saved checkpoint to /data/checkpoints/mobilenetv2-20e/epoch_020
```

## 11. 复现步骤

### 11.1 构建

```bash
cmake -S . -B build/release -G Ninja -DUSE_CUDA=ON -DUSE_NCCL=ON -DUSE_OMP=ON -DBUILD_TEST=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build/release -j16 --target cifar10 test_module_cpu test_module_cuda test_optimizer_cpu test_optimizer_cuda test_checkpoint_cpu test_checkpoint_cuda
```

### 11.2 ResNet18 训练

```bash
./build/release/cifar10 --dataset=/data/datasets/cifar-10-batches-bin --model=resnet18 --device=cuda --batch_size=128 --epochs=20 --checkpoint_dir=/data/checkpoints/resnet18-20e
```

### 11.3 MobileNetV2 训练

```bash
./build/release/cifar10 --dataset=/data/datasets/cifar-10-batches-bin --model=mobilenetv2 --device=cuda --batch_size=128 --epochs=20 --checkpoint_dir=/data/checkpoints/mobilenetv2-20e
```

### 11.4 恢复与仅评测

```bash
./build/release/cifar10 --dataset=/data/datasets/cifar-10-batches-bin --model=mobilenetv2 --device=cuda --resume=/data/checkpoints/mobilenetv2-20e/epoch_020 --eval_only
```

### 11.5 回归测试

```bash
./build/release/tests/module/test_module_cpu --gtest_brief=1
./build/release/tests/module/test_module_cuda --gtest_brief=1
./build/release/tests/optimizer/test_optimizer_cpu --gtest_brief=1
./build/release/tests/optimizer/test_optimizer_cuda --gtest_brief=1
./build/release/tests/checkpoint/test_checkpoint_cpu --gtest_brief=1
./build/release/tests/checkpoint/test_checkpoint_cuda --gtest_brief=1
```

## 12. 当前边界与风险

1. 当前训练与吞吐结果为单卡数据，没有测量 DDP 或双卡加速比。
2. 双 RTX 5090 机器为跨 NUMA `SYS` 互联，无 NVLink/P2P；后续双卡结果必须明确互联条件。
3. CPU Conv2d 是正确性参考实现，性能目标由 CUDA cuDNN 路径承担。
4. 当前训练使用 float32，尚未提交 AMP/BF16 的精度和吞吐数据。
5. ResNet18 的最终 test loss 与 train loss 未在现有摘要中单独固化，报告没有用推测值补齐。
6. 赛题正式评分细则和指定硬件若发生变化，需要在相同代码上重新测量。

## 13. 下一阶段计划

1. 按正式评分细则在指定平台复测精度、吞吐、显存和恢复行为。
2. 保存每个平台的完整训练日志、测试截图和环境信息，用于 PR 描述。
3. 在统一 batch、数据顺序与计时区间下补充 PyTorch 同机基线。
4. 若双卡为加分项，先验证样本分片与梯度一致性，再报告 DDP 加速比。
5. 评估 AMP/BF16、cuDNN algorithm 选择和数据预取对吞吐的影响。
6. 根据上游 review 意见补充边界测试和接口文档。

## 14. 中期结论

T2-2-2 已完成从基础算子到两种视觉模型完整训练的闭环，核心功能、精度、单卡吞吐和 checkpoint 均有实测证据。ResNet18 与 MobileNetV2 都超过 80% 精度门槛，六套 CPU/CUDA 回归全部通过。下一阶段重点是适配正式评分口径、补齐多平台截图和可选加分项，而不是继续以未测量数据扩张报告范围。
