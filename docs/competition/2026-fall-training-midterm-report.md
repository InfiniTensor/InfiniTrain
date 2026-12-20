# 2026 秋季训练系统赛道中期报告

> 更新日期：2026-12-04<br>
> 参赛者：于鸿伟（GitHub：`hongwei-2026`）<br>
> 赛题：T2-1 View / Stride / Transpose 功能开发；T2-2-2 视觉模型训练支持

## 1. 当前结论

已完成双 RTX 5090 环境、CUDA/NCCL 构建和基线验证。T2-1 已形成可运行实现，并完成 CPU、CUDA、自动微分、混合精度和 Context Parallel 回归；T2-2-2 已完成技术路径与硬件可行性确认，下一阶段进入模型、算子、数据集和 DDP 实现。

仓库：<https://github.com/hongwei-2026/InfiniTrain>

## 2. 环境

| 项目 | 配置 |
| --- | --- |
| GPU | 2 × NVIDIA GeForce RTX 5090 |
| 单卡显存 | 32 GB |
| CUDA 架构 | Blackwell，SM 120 |
| 驱动 / Toolkit | 610.43.02 / CUDA 12.8.61 |
| PyTorch | 2.6.0a0+nv25.01 |
| cuDNN | 9.7.0 |
| NCCL | 运行时使用 2.27.3 |
| 构建工具 | GCC/G++ 13.3、CMake 3.31.4、Ninja |

两张卡通过跨 NUMA 的 `SYS` 路径互联，无 NVLink，CUDA peer access 为 `False`。该机器可以完成两个赛题的功能与双卡验证，但 T2-2-2 的 DDP 加速比需要以实测为准。

## 3. 基线

主干提交 `9df8a0c` 的基线结果为 335 项测试、317 通过、18 条按设备条件跳过、0 失败。镜像原带 NCCL 2.25.1 在 RTX 5090 上出现共享内存上限兼容问题；隔离使用 NCCL 2.27.3 后，双进程 AllReduce 正常，两个 rank 均得到 `sum=3.0`。

## 4. T2-1 阶段成果

### 4.1 功能

- Tensor 增加 stride 与 storage offset 元数据，以及 `Strides()`、`StorageOffset()`、`IsContiguous()` 和 view-stride 推导。
- `View`、`Reshape`、`Transpose`、`Permute`、`Slice`、`Narrow`、`Split`、`Chunk` 和 `Expand` 支持视图语义；能表示时共享存储，不能表示时才物化。
- 新增 CPU/CUDA `Contiguous`，按逻辑索引正确收集非连续数据。
- 自动微分可穿过转置、切片、拆分和扩展视图；混合精度转换不会再产生悬空依赖。
- CUDA Matmul 直接消费行主序、列主序、带 padding 及分组 batch 的常见 stride 布局。
- CUDA mask 与标量比较直接读取 strided view；`GLOG_v=1` 可输出隐式物化的形状和步长反馈。

### 4.2 正确性

新增 6 个 stride 专项测试，覆盖零拷贝、storage offset、非兼容 reshape、stride-0 expand、split/permute 与 BF16 autocast 反向传播，CPU/CUDA 均通过。

低并发全量回归共 341 项：339 项由 CTest 通过；`test_lora_cuda` 和 `test_transformer_cuda` 被测试清单固定的 10 秒超时截断。两个程序随后独立运行均返回 0：LoRA 19/19 通过（5.92 秒）；Transformer 19 通过、2 条 CPU-only 跳过、0 失败（10.95 秒）。Context Parallel 的 `zigzag.p2p_cp2` 等组合通过。

### 4.3 性能证据

在同一 RTX 5090、同一 `StandardAttention` 用例上用 Nsight Systems 对比主干与当前实现：

| 指标 | 主干 | 当前实现 | 变化 |
| --- | ---: | ---: | ---: |
| Transpose/Slice/Contiguous 搬运实例 | 9 | 1 | -88.9% |
| 上述搬运 GPU 时间 | 16.192 μs | 1.408 μs | **-91.3%** |
| 用例全部 GPU kernel 时间 | 33.824 μs | 19.648 μs | **-41.9%** |

剩余 1 次物化来自注意力输出 `(B,H,T,D) -> (B,T,H,D)` 后为线性层构造连续 `(B,T,C)`，属于当前下游布局要求。尚未以官方 Llama3.2-1B 配置给出最终 step-time 结论，该项将在正式验收阶段补齐。

## 5. T2-2-2 路径

目标闭环为：CIFAR-10 数据读取与确定性切分 → Conv2d/Pooling/BatchNorm 等 CPU/CUDA 算子 → ResNet18 与 MobileNetV2 → SGD momentum/weight decay → checkpoint → PyTorch 数值对齐 → 20 epoch 精度与 cuDNN 吞吐 → 双卡 DDP。

当前 2 × RTX 5090 满足单卡训练和双卡 DDP 的卡数要求。考虑无 NVLink/P2P，先保证两卡样本不重叠、梯度误差不超过 `1e-5`，再评估能否达到 1.5× 加速比；如互联成为瓶颈，最终性能加分项应迁移到 NVLink 或更高带宽互联机器复测。

## 6. 下一阶段

1. 整理并提交 T2-1 分支、报告、荣誉承诺、引用和 profiler 截图。
2. 完成 T2-2-2 基础算子、模型和训练入口，先用小批量与 PyTorch 对齐。
3. 跑完整 20 epoch 精度、单卡吞吐及双卡 DDP 指标。
4. 按官方指定硬件补测，并在两个 PR 中分别附各平台截图与最终报告。
