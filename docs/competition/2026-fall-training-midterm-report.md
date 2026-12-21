# 2026 秋季训练系统赛道中期报告

> 更新日期：2026-12-21
>
> 参赛者：于鸿伟（GitHub：`hongwei-2026`）
>
> 赛题：T2-1 View / Stride / Transpose；T2-2-2 视觉模型训练支持

## 当前成果

两个赛题均已建立独立提交分支。T2-1 已完成 stride-aware 零拷贝视图、CPU/CUDA 正确性回归及 attention 性能分析；T2-2-2 已完成 ResNet18、MobileNetV2、训练算子、CIFAR-10 pipeline、SGD checkpoint，以及单卡完整精度、性能与回归验收。

仓库：<https://github.com/hongwei-2026/InfiniTrain>

## 硬件与软件环境

- 2 × RTX 5090 32 GB，Blackwell SM 120
- Driver 610.43.02，CUDA 12.8.61，cuDNN 9.7.0
- NCCL 2.27.3（隔离替换镜像自带的 2.25.1）
- GCC/G++ 13.3，CMake 3.31.4，Ninja
- 两卡为跨 NUMA `SYS` 互联，无 NVLink 和 CUDA peer access

## T2-1 阶段结论

- Tensor 引入 stride/storage-offset 视图模型，View、Transpose、Slice、Split、Expand 等在可表示时共享存储。
- 新增 CPU/CUDA Contiguous，并在不支持 stride 的算子边界按需物化。
- stride 专项 6/6 通过；全量测试无失败。
- `StandardAttention` 中视图相关搬运 kernel 由 9 次降至 1 次，GPU 时间由 16.192 μs 降至 1.408 μs；用例总 kernel 时间由 33.824 μs 降至 19.648 μs。

## T2-2-2 阶段结论

- 完成 CPU/CUDA Conv2d（CUDA 使用 cuDNN）、BatchNorm2d、ReLU/ReLU6、GlobalAvgPool2d。
- 完成 CIFAR ResNet18 与 MobileNetV2，覆盖普通卷积和 depthwise/grouped convolution。
- 完成 SGD momentum/weight decay、命名状态、checkpoint 保存和恢复。
- 完成官方 CIFAR-10 binary 数据加载、归一化、随机裁剪/翻转、确定性 shuffle。
- ResNet18 20 epoch 实测达到 **91.62%**，batch 128 训练吞吐约 **4,060 samples/s**。
- MobileNetV2 20 epoch 实测达到 **87.50%**，最终测试 loss **0.371760**；batch 128 训练吞吐约 **1,774 samples/s**。
- 模块、优化器和 checkpoint 的 CPU/CUDA 六套回归合计 **148/148** 通过。

## 下一阶段

1. 整理可复现日志、结果截图、报告、`HONOR_CODE.md` 和 `REFERENCE.md`，提交两个独立 PR。
2. 根据正式评分细则补充指定硬件平台的复测数据。
3. 双卡 DDP 与 PyTorch 同机基线作为后续可选扩展；只有完成梯度一致性和统一测量口径后才纳入正式结果。
