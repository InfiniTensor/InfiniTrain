# CUDA 复测结果（2026-12-21）

## 环境与构建

RTX 5090 32 GiB、驱动 610.43.02、CUDA 12.8.61、cuDNN 9.7、CMake 3.31.4、GCC 13.3.0。CUDA 构建启用测试和可选 cuDNN，关闭 NCCL，编译目标为 `sm_120`。源码文件与 PR 提交 `51f8f50525e02e812d439cff95bbc8b82f967ca7` 中 68 个源码文件一致。执行 `cmake --build cuda -j4` 后，再运行 `ctest --test-dir cuda --output-on-failure -j1`。

CTest 注册 336 项，316 项执行通过、20 项跳过，失败 0 项。10 项 CUDA 测试全部执行通过。测试汇总见 [ctest-summary.txt](ctest-summary.txt)。

## 三步 CUDA 对齐

ResNet-18 和 MobileNetV2 分别覆盖 batch 1、8、128，以及 32×32、64×64 输入。每格三步，固定输入、初始权重和标签，与确定性 PyTorch CUDA 参考比较。12 格全部通过，共检查 17,220 个张量条目。

| 项目 | 实测最大误差 | 阈值结果 |
|---|---:|---|
| Logits 最大绝对误差 | `2.861e-6` | 通过 |
| Logits relative L2 | `1.477e-6` | 通过 |
| Logits 误差 P50 / P95 / P99 | `9.537e-7 / 1.681e-6 / 2.625e-6` | 通过 |
| 参数梯度 | 3,960 项逐元素相同 | 通过 |
| 模型参数和状态 | 7,848 项逐元素相同 | 通过 |
| BN running statistics | 最大绝对误差为 0 | 通过 |
| Loss 最大绝对误差 | `9.537e-7` | 通过 |
| 三步 loss 相对误差 | `1.898e-7` | 通过 |

见 [逐格汇总](summary.csv)、[运行状态](matrix-status.txt) 和 [12 格逐项比较](matrix/)。

## 短训与重载

两款模型各完成 3 步 CUDA 短训，并用独立进程重载 checkpoint，在完整 10,000 张测试集上评估。ResNet-18 训练内和重载评估均命中 999 张，loss 分别为 1363.142405 和 1363.141925。两次评估 batch 分别为 8 和 512。MobileNetV2 两次均命中 1,000 张，loss 均为 2.318240372，batch 均为 128。短训结果只验证训练和重载链路，不代表 20 轮精度。

## 限制

本次 CUDA 对照使用确定性 PyTorch 参考。历史参考曾在部分 CUDA 格报告差异，因此严格对齐的官方状态仍为 `PARTIAL`，需评审确认参考设置的适用方式。未运行 20 轮训练、CUDA 性能矩阵或双卡 DDP。
