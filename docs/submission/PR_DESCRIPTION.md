# [2026秋季][T2-2-2] ZZY123-OSS

> 2026 秋季启元人工智能大赛 · 训练系统赛道 `T2-2-2`「InfiniTrain 小型视觉模型训练支持」· 中期初版 PR
> 队伍：`nwpu`（西北工业大学，3 人：支泽远、肖林卓、何世杰）
> 分支：`2026-fall-ZZY123-OSS-T2-2-2` → `InfiniTensor/InfiniTrain:master`

## 赛题报告与声明

- [中期技术报告（Markdown）](https://github.com/ZZY123-OSS/InfiniTrain/blob/2026-fall-ZZY123-OSS-T2-2-2/docs/submission/中期技术报告.md) · [中期技术报告（DOCX）](https://github.com/ZZY123-OSS/InfiniTrain/blob/2026-fall-ZZY123-OSS-T2-2-2/docs/submission/中期技术报告.docx)
- [署名的 HONOR_CODE.md](https://github.com/ZZY123-OSS/InfiniTrain/blob/2026-fall-ZZY123-OSS-T2-2-2/HONOR_CODE.md) · [REFERENCE.md（HONOR_CODE 中提及的引用清单）](https://github.com/ZZY123-OSS/InfiniTrain/blob/2026-fall-ZZY123-OSS-T2-2-2/REFERENCE.md)
- [CIFAR-10 使用指南](https://github.com/ZZY123-OSS/InfiniTrain/blob/2026-fall-ZZY123-OSS-T2-2-2/docs/cifar10_usage_guide.md)

## 平台输出与测试结果截图（RTX 5090 / CUDA 12.8）

以下截图逐字取自本 PR 内的真实训练日志 [`docs/training_logs/resnet18_train.log`](https://github.com/ZZY123-OSS/InfiniTrain/blob/2026-fall-ZZY123-OSS-T2-2-2/docs/training_logs/resnet18_train.log) 与 [`docs/training_logs/mobilenetv2_train.log`](https://github.com/ZZY123-OSS/InfiniTrain/blob/2026-fall-ZZY123-OSS-T2-2-2/docs/training_logs/mobilenetv2_train.log)。

### ResNet-18（CIFAR-10，20 epoch，第 20 轮 test accuracy 92.02%）

![ResNet-18 RTX 5090 CUDA 训练结果](https://raw.githubusercontent.com/ZZY123-OSS/InfiniTrain/2026-fall-ZZY123-OSS-T2-2-2/docs/submission/screenshots/resnet18_cuda_result.png)

### MobileNetV2（width_mult=1.0，20 epoch，第 20 轮 test accuracy 87.76%）

![MobileNetV2 RTX 5090 CUDA 训练结果](https://raw.githubusercontent.com/ZZY123-OSS/InfiniTrain/2026-fall-ZZY123-OSS-T2-2-2/docs/submission/screenshots/mobilenetv2_cuda_result.png)

## 实现范围

### 已完成
- [x] **8 个视觉算子 CPU + CUDA 实现**：Conv2d（含 `groups` 分组卷积，depthwise / 1×1 pointwise）、BatchNorm2d（train/eval 双模式、running_mean/running_var buffer）、ReLU、ReLU6、MaxPool2d、AdaptiveAvgPool2d（GAP）、Flatten、残差 Add；前向与反向均接入 Autograd
- [x] **CUDA Conv2d 主路径为 im2col + cuBLAS GEMM**（`infini_train/src/kernels/cuda/conv2d.cu`），非 GEMM 分支使用自写 kernel；`CMAKE_CUDA_ARCHITECTURES` 含 `120`（RTX 5090 / sm_120）
- [x] **SGD 优化器扩展**：momentum=0.9、weight_decay=5e-4，CPU 直接路径 + GPU `sgd_step.cu` kernel
- [x] **Module 递归 train()/eval() 切换**，区分 parameter 与 buffer，BatchNorm running statistics 不进入 Optimizer
- [x] **ResNet-18（CIFAR-10 版）**：参数量 **11,173,962**，与 PyTorch 参考实现一致
- [x] **MobileNetV2（width_mult = 1.0）**：参数量 **2,236,682**（PyTorch 参考 2,236,232），InvertedResidual + depthwise separable conv
- [x] **CIFAR-10 训练管线**：数据加载、padding 4 随机裁剪 + 水平翻转 + Normalize、cosine LR、训练/评估循环、日志输出 epoch/step/loss/acc/吞吐
- [x] **PyTorch 数值对齐**：单算子前向与反向（Conv2d / BN2d / ReLU / ReLU6 / MaxPool2d / GAP）误差 ≤ 1e-6

### Checkpoint 与 DDP（中期状态）
- [x] **Checkpoint 保存/加载**：模型参数、Optimizer 状态（momentum buffer）、lr_scheduler、BatchNorm running stats、rng_state、trainer_state；保留最近 3 个版本
- [x] **单卡断点续训闭环**：从 step 7820 恢复，loss 无缝衔接（0.0869 → 0.0886），test_acc 连续（91.78% → 91.86%）
- [x] **DDP 适配代码与校验脚本已合入**：`scripts/check_ddp_sharding.py`、`scripts/compare_ddp_grads.py`、`scripts/compare_ddp_logs.py`；`infini_run --nproc_per_node=2` 可启动，world_size/rank 分片逻辑正确
- ⚠️ **双卡 DDP allReduce 实跑**：当前容器环境 NCCL 将双卡识别为 `nNodes=2`（非单机双卡），allReduce 报 cuda error（禁用 P2P/SHM 后仍失败），属环境限制；中期暂不声称双卡梯度同步已通过验收，后续在标准单机双卡环境补测
- ⚠️ **跨拓扑 1→2 卡 checkpoint resume**：被断言拒绝（`start_epoch*steps_per_epoch+start_step == global_step`，4106 vs 7820），为预期保护行为

### 工程质量与 CI
- [x] clang-format（clang-format-16）全量通过；Black（Python）17 个脚本全量通过
- ⚠️ **CI 状态（如实）**：`Format Check`、`clang-tidy`、`IWYU` 三个 GitHub Actions workflow 当前均为 `action_required`（需仓库维护者批准后才会触发运行），**尚未运行通过**，不声明 CI 已通过
- ⚠️ clang-tidy / IWYU 本地未执行：需 LLVM 18 + IWYU 工具链，当前云环境暂缺

## 关键实测数据

### 训练精度（CIFAR-10，20 epoch，bs=128，SGD momentum=0.9，cosine lr=0.1，基准增强）

| 模型 | 参数量 | 最终 train_acc | 第 20 epoch test_acc | 赛题门槛 | 结果 |
|------|--------|---------------|---------------------|----------|------|
| ResNet-18 | 11,173,962 | 97.234% | **92.02%** | ≥ 80% | 达标 |
| MobileNetV2 | 2,236,682 | 89.408% | **87.76%** | ≥ 70% | 达标 |

### 算子数值对齐（CPU，vs PyTorch）

| 算子 | max_abs | rel_L2 | 阈值 | 结果 |
|------|---------|--------|------|------|
| Conv2d forward（std / stride2 / 1×1 / depthwise） | ≤ 1.5e-6 | ≤ 4.2e-7 | ≤ 1e-4 | 通过 |
| Conv2d backward（grad_input / grad_weight） | < 1e-6 | < 1e-6 | ≤ 1e-4 | 通过 |
| BatchNorm2d（train / eval） | ≤ 1.1e-6 | ≤ 3.5e-7 | ≤ 1e-4 | 通过 |
| ReLU / ReLU6 / MaxPool2d | 0 | 0 | ≤ 1e-4 | 通过 |
| AdaptiveAvgPool2d（output=1） | 4.4e-8 | 1.2e-8 | ≤ 1e-4 | 通过 |

### 性能（RTX 5090，CUDA 12.8，FP32）

| 指标 | ResNet-18 | MobileNetV2 |
|------|-----------|-------------|
| 每 epoch 耗时（双模型并行时） | 23.54 s | 15.05 s |
| 每 epoch 耗时（单模型独占） | ~11.5 s | ~12 s |
| GPU 显存占用 | 1502 MiB / 32607 MiB | 1342 MiB / 32607 MiB |

> 训练日志位置：`docs/training_logs/resnet18_train.log`、`docs/training_logs/mobilenetv2_train.log`（本 PR 内可直接查阅）。

## 复现步骤

```bash
# 1. 编译（CUDA，含 sm_120）
cmake .. -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
make -j$(nproc) cifar10_train mobilenetv2_train

# 2. 准备 CIFAR-10 数据（raw float32 NCHW images + int64 labels）
#    详见 docs/cifar10_usage_guide.md

# 3. 训练 ResNet-18
./cifar10_train --data_dir /data/cifar10_data --bs 128 --epochs 20 --lr 0.1 --device cuda --save

# 4. 训练 MobileNetV2
./mobilenetv2_train --data_dir /data/cifar10_data --bs 128 --epochs 20 --lr 0.1 --device cuda --save

# 5. 算子对齐测试
./conv2d_test && ./pool_test && ./bn_test
```

## 团队分工

| 成员 | 职责 | 产出 |
|------|------|------|
| 支泽远（A） | 框架 / 算子 | Conv2d / BatchNorm2d CPU 实现、Autograd 接入、Module train/eval patch |
| 肖林卓（B，队长） | 模型 / 训练 | ResNet-18 / MobileNetV2 组装、训练脚本、SGD 扩展、Checkpoint |
| 何世杰（C） | 工程 / 验证 | CUDA kernel 实现、对齐测试、PyTorch 参考脚本、DDP、文档 |

## 环境信息

- GPU：NVIDIA GeForce RTX 5090（32GB，sm_120）×2
- CUDA 12.8.61、gcc 13.3.0、CMake 3.31.4、Ubuntu 24.04
- PyTorch 参考实现：2.6.0（CUDA build）
