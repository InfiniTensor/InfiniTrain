# T2-2-2：InfiniTrain 视觉模型训练支持报告

## 摘要

本实现为 InfiniTrain 补齐 CIFAR-10 上 ResNet18 与 MobileNetV2 的端到端训练能力，覆盖 CPU/CUDA 卷积、BatchNorm2d、ReLU/ReLU6、全局平均池化、模型训练/评测状态、SGD momentum/weight decay、CIFAR-10 数据增强以及模型与优化器 checkpoint。CUDA 卷积直接调用 cuDNN，支持普通卷积、分组卷积和 MobileNetV2 所需的 depthwise 卷积。

在单张 RTX 5090（32 GB）上，使用统一的 20 epoch 配置，ResNet18 达到 **91.62%** 测试准确率，MobileNetV2 达到 **87.50%**；两者均高于赛题 80% 门槛。

## 实现范围

### 算子与框架能力

- `Conv2d`：CPU float32 参考实现；CUDA cuDNN 前向、输入梯度、权重梯度和 bias 梯度；支持 stride、padding、dilation、groups。
- `BatchNorm2d`：训练/评测分支、affine 参数、running mean/variance，并使用无偏方差更新运行统计量。
- `ReLU` / `ReLU6`：CPU/CUDA 前向与反向；MobileNetV2 使用标准 ReLU6。
- `GlobalAvgPool2d`：将 NCHW 特征图归约为 NC。
- `Module::Train()` / `Eval()`：递归传播训练状态。
- `SGD`：momentum、weight decay、命名 velocity 状态及 checkpoint 恢复。
- 通用修复：`no_grad` 推理时为自定义 Autograd Function 初始化全 false 的输入梯度元数据，避免卷积推理越界；checkpoint planner 支持 SGD 状态。
- 构建系统：允许 `CMAKE_CUDA_ARCHITECTURES` 覆盖默认架构列表，可在 Blackwell 环境显式生成 SM 120 代码。

### 数据与训练入口

- 读取官方 CIFAR-10 binary batches；可接受数据目录或其上一级目录。
- CHW 归一化：mean `(0.4914, 0.4822, 0.4465)`，std `(0.2470, 0.2435, 0.2616)`。
- 训练增强：padding=4 随机裁剪、随机水平翻转；shuffle 与增强由 seed/epoch 确定。
- ResNet18 使用 CIFAR stem（3×3、stride 1、无 max-pool）。
- MobileNetV2 使用 CIFAR stem、depthwise separable inverted residual 和 ReLU6。
- SGD 默认参数：learning rate 0.1、momentum 0.9、weight decay 5e-4；20 epoch cosine decay。
- 支持 `--resume`、`--eval_only`、`--max_steps` 与 `--max_eval_batches`，便于恢复、验收和快速冒烟。

## 验收环境

- GPU：NVIDIA GeForce RTX 5090 32 GB
- CUDA 架构：Blackwell SM 120
- Driver / CUDA Toolkit：610.43.02 / 12.8.61
- cuDNN：9.7.0
- 编译：GCC/G++ 13.3、CMake 3.31.4、Ninja，Release
- 数据集：CIFAR-10 binary，MD5 `c32a1d4ab5d03f1284b67883e8d87530`

## 正确性与训练结果

| 项目 | 结果 |
| --- | ---: |
| Conv2d CPU/CUDA 前向与反向 | 通过 |
| BatchNorm2d CPU/CUDA | 通过 |
| ReLU/ReLU6 CPU/CUDA 前向与反向 | 通过 |
| ResNet18 / MobileNetV2 CPU 与 CUDA 前向 | 通过 |
| SGD momentum + weight decay | 通过 |
| SGD checkpoint 保存与恢复 | 通过 |
| ResNet18，20 epoch，测试准确率 | **91.62%** |
| ResNet18，第 20 epoch 测试 loss | **0.262754** |
| ResNet18，第 20 epoch 训练 loss | **0.091362** |
| ResNet18，batch 128，训练吞吐 | **4,067 samples/s** |
| MobileNetV2，20 epoch，测试准确率 | **87.50%** |
| MobileNetV2，第 20 epoch 测试 loss | **0.371760** |
| MobileNetV2，第 20 epoch 训练 loss | **0.302905** |
| MobileNetV2，batch 128，训练吞吐 | **约 1,774 samples/s** |

ResNet18 从第 9 epoch 起超过 80%（81.84%），最终第 20 epoch 测试准确率为 91.62%、测试 loss 为 0.262754、训练 loss 为 0.091362。单轮训练 12.29 秒，吞吐 4,067 samples/s；吞吐统计包含数据读取、增强、前向、反向与 SGD 更新，不包含每轮结束后的测试集评测和 checkpoint 写入。

MobileNetV2 在第 16、17、18、19、20 epoch 的测试准确率依次为 84.28%、85.69%、86.66%、87.20%、87.50%。第 20 epoch 单轮训练耗时 28.18 秒，吞吐 1,774 samples/s；最终 checkpoint 保存于 `/data/checkpoints/mobilenetv2-20e/epoch_020`。该结果为单卡实测，不包含 DDP 或双卡加速。

checkpoint 冒烟验证中，保存后从 global step 1 恢复；恢复后的首步 loss 从保存前的 2.416728 下降到 2.179569，模型参数、SGD velocity 和 TrainerState 均成功加载。

最终回归在同一 CUDA 环境执行：`test_module_cpu` 10/10、`test_module_cuda` 10/10、`test_optimizer_cpu` 27/27、`test_optimizer_cuda` 27/27、`test_checkpoint_cpu` 37/37、`test_checkpoint_cuda` 37/37，合计 **148/148** 通过。

## 复现命令

```bash
cmake -S . -B build/release -G Ninja \
  -DUSE_CUDA=ON -DUSE_NCCL=ON -DUSE_OMP=ON \
  -DBUILD_TEST=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build/release -j16 --target cifar10

./build/release/cifar10 \
  --dataset=/data/datasets/cifar-10-batches-bin \
  --model=resnet18 --device=cuda --batch_size=128 --epochs=20 \
  --checkpoint_dir=/data/checkpoints/resnet18-20e

./build/release/cifar10 \
  --dataset=/data/datasets/cifar-10-batches-bin \
  --model=mobilenetv2 --device=cuda --batch_size=128 --epochs=20 \
  --checkpoint_dir=/data/checkpoints/mobilenetv2-20e
```

恢复与评测：

```bash
./build/release/cifar10 \
  --dataset=/data/datasets/cifar-10-batches-bin \
  --model=resnet18 --device=cuda \
  --resume=/data/checkpoints/resnet18-20e/epoch_020 --eval_only
```

## 已知边界

- CPU Conv2d 是用于正确性与硬件无关回归的 float32 参考实现，性能目标由 CUDA cuDNN 路径承担。
- 当前结果覆盖赛题基础验收的单卡训练闭环，未提交未经实测的 DDP 或双卡加速数据。
- 本机两张 RTX 5090 经 PCIe/跨 NUMA `SYS` 路径互联，无 NVLink/P2P；后续若评测双卡结果，需要单独验证梯度一致性，并明确互联条件。
