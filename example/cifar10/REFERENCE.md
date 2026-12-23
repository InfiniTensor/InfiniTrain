# REFERENCE.md — 2026 秋季启元人工智能大赛参考资源说明

## 参赛信息

- **赛题编号 / 名称**：训练系统赛道 · 赛题 2-2（`T2-2-2`，`InfiniTrain` 小型视觉模型训练支持）
- **GitHub ID**：`Xio-Shark`
- **提交日期**：`2026-12-24`

---

## 情况 2：有参考外部开源代码及相关资源

### 参考资源 #1

1. **参考开源项目/资源名称**：InfiniTrain (`InfiniTensor/InfiniTrain`)
2. **参考资源链接**：<https://github.com/InfiniTensor/InfiniTrain>
3. **参考的具体内容**：
   - 框架基础组件：`infini_train/include/autograd/function.h`、`infini_train/include/dispatcher.h`、`infini_train/include/nn/modules/module.h`、`infini_train/include/autocast.h`、`infini_train/include/optimizer.h`、`infini_train/include/checkpoint/checkpoint.h`、`infini_train/include/nn/parallel/ddp/distributed_data_parallel.h`；
   - 现有 CUDA/CPU 算子范式：`infini_train/src/kernels/cuda/common/gemm.cu`、`infini_train/src/kernels/cuda/linear.cu`、`infini_train/src/kernels/cuda/accumulate_grad.cu`、`infini_train/src/kernels/cpu/accumulate_grad.cc`、`infini_train/src/autograd/normalization.cc`；
   - 示例训练结构：`example/mnist/` 与 `example/gpt2/` 的 CLI、checkpoint 与 DDP 接入方式。
4. **本人对参考内容的修改与优化说明**：
   - 在现有 `Module` 基类上扩展递归 `Train(bool)` / `Eval()`、`NamedBuffers` 与 `To(DataType)` 非浮点 buffer 保护；
   - 在框架层新建 `nn::vision` 统一布局与连续性校验边界；
   - 独立设计并实现了 `Conv2d`（含 NHW-Packed 单次 GEMM、合并反向 `Conv2dBackwardInputWeight` 单次 `dy` 转置与工作区复用、Winograd `F(2×2, 3×3)`、Shared-Memory Halo-Tiled 3×3 Depthwise、1×1 零拷贝直连 GEMM、grouped conv 与原子无冲突 gather `col2im`）、`BatchNorm2d`（含 Split-N 块平移零内循环 FP64 除法统计 + Chan 并行 Welford 合并 + 训练态位级等价 `BN+ReLU/ReLU6` 融合 + 128-bit 向量化与混合精度激活原生支持）、`MaxPool2d`、`AdaptiveAvgPool2d`、`ReLU`、`ReLU6`、`Flatten`、`KaimingNormal` 与 `SGD(momentum, weight_decay)` 全部 CPU/CUDA 前反向算子；
   - 在 `CudaBlasHandle` 中新增可选 `INFINI_CUBLAS_WORKSPACE_MB` 工作区配置（默认 `0` 保持原行为）；
   - 扩展 `Linear` / `Elementwise` / `AccumulateGrad` CUDA Kernel 支持 `kFLOAT16` 并补充轻量动态 `GradScaler`；
   - 独立实现模块化 CIFAR-10 ResNet-18 / MobileNetV2、双缓冲确定性异步 `VisionDataLoader`、ViT `PatchEmbed` 扩展性单测、PyTorch 单一配置对齐管线与双卡 DDP 验证脚本。
5. **开源协议类型**：Apache-2.0
6. **其他补充说明**：本项目为大赛目标上游仓库。

---

### 参考资源 #2

1. **参考开源项目/资源名称**：PyTorch (`pytorch/pytorch`) 与 TorchVision (`pytorch/vision`)
2. **参考资源链接**：
   - <https://docs.pytorch.org/docs/stable/nn.html>
   - <https://github.com/pytorch/pytorch/blob/main/torch/nn/modules/batchnorm.py>
   - <https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py>
   - <https://github.com/pytorch/vision/blob/main/torchvision/models/mobilenetv2.py>
3. **参考的具体内容**：
   - 算子数学语义与默认参数：`nn.Conv2d`、`nn.BatchNorm2d`（含 `running_var` 无偏方差更新与 `num_batches_tracked` 计数语义、`torch.amp.autocast` 下低精度激活 + FP32 统计量语义）、`nn.MaxPool2d`、`nn.AdaptiveAvgPool2d`、`nn.ReLU6`、`nn.init.kaiming_normal_` 与 `optim.SGD`（含 weight decay + momentum 顺序）；
   - 网络结构配置：`BasicBlock` / ResNet-18 与 `InvertedResidual` / MobileNetV2（`width_mult=1.0`、`make_divisible` 通道对齐规则）。
4. **本人对参考内容的修改与优化说明**：
   - 参考公开 API 语义、公式定义与模型超参。通过固定输入的独立实验对照 CPU 通道分块、CUDA depthwise 归约顺序、BatchNorm 舍入和 SGD 动量更新，未直接拷贝 PyTorch/ATen 底层 C++/CUDA 源码；
   - 将 CIFAR-10 ResNet-18 与 MobileNetV2 结构抽取为 `example/cifar10/model_config.json` 单一真相源，分别在 C++ (`InfiniTrain`) 与 Python 对标脚本 (`example/cifar10/scripts/model_configs.py`) 中驱动构建，确保逐层严格对齐。
5. **开源协议类型**：BSD-3-Clause
6. **其他补充说明**：PyTorch 仅用于离线导出对齐基准权重与性能参照，运行时 `InfiniTrain` 核心计算零外部深度学习框架依赖。

---

### 参考资源 #3

1. **参考开源项目/资源名称**：学术论文 — ResNet、MobileNetV2、Batch Normalization、Kaiming Init、Winograd Convolution 与 Parallel Welford Variance
2. **参考资源链接**：
   - He et al., *Deep Residual Learning for Image Recognition* (CVPR 2016, arXiv:1512.03385)
   - Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks* (CVPR 2018, arXiv:1801.04381)
   - Ioffe & Szegedy, *Batch Normalization* (ICML 2015, arXiv:1502.03167)
   - He et al., *Delving Deep into Rectifiers* (ICCV 2015, arXiv:1502.01852)
   - Lavin & Gray, *Fast Algorithms for Convolutional Neural Networks* (CVPR 2016, arXiv:1509.09308)
   - Chan, Golub, LeVeque, *Updating Formulae and a Pairwise Algorithm for Computing Sample Variances* (1979)
3. **参考的具体内容**：
   - ResNet-18 CIFAR 3×3 Stem 结构、MobileNetV2 倒残差结构、BatchNorm 前反向梯度公式、Kaiming `fan_out` 初始化方差公式、Winograd `F(2×2, 3×3)` 常数变换矩阵 (`B^T`, `G`, `A^T`) 以及 Chan 并行 Welford 方差合并公式。
4. **本人对参考内容的修改与优化说明**：
   - 全部 CUDA/CPU 实现均基于标准数学推导独立编码，针对 `InfiniTrain` 的 NCHW 连续内存布局与 `cublasGemmStridedBatchedEx` / `cublasGemmEx` 接口定制了变换核、融合 bias 加法、Split-N 块平移归约与多算法消融开关。
5. **开源协议类型**：公开学术论文（算法数学公式）
6. **其他补充说明**：无。

---

### 参考资源 #4

1. **参考开源项目/资源名称**：CIFAR-10 Dataset (Krizhevsky, 2009)
2. **参考资源链接**：<https://www.cs.toronto.edu/~kriz/cifar.html>
3. **参考的具体内容**：CIFAR-10 官方二进制格式（`data_batch_1..5.bin`、`test_batch.bin`，每样本 3,073 字节）与标准通道归一化常数。
4. **本人对参考内容的修改与优化说明**：在 `example/cifar10/dataset.{h,cc}` 与 `vision_dataloader.{h,cc}` 中从零用 C++20 实现二进制解析、随机裁剪/翻转、确定性种子混合与双缓冲异步预取。
5. **开源协议类型**：学术公开数据集
6. **其他补充说明**：数据集不提交入 Git 仓库，由 `example/cifar10/scripts/download_cifar10.py` 或官方离线包按需加载。

---

### 参考资源 #5

1. **参考开源项目/资源名称**：NVIDIA cuDNN Frontend 和 cuDNN 运行库（可选）。
2. **参考资源链接**：<https://github.com/NVIDIA/cudnn-frontend>、<https://docs.nvidia.com/deeplearning/cudnn/>。
3. **参考的具体内容**：Frontend 计划构建、数值属性、工作区管理和 cuDNN spatial BatchNorm 前反向接口。
4. **本人实现**：`vision_cudnn.cc` 按线程和设备复用句柄、绑定当前流并缓存可复用的设备 workspace（单次上限 64 MiB，大尺寸回退至流有序临时 Tensor）与 `BatchNorm2d` 张量描述符，按 `(形状, 方向, deterministic)` 缓存合格的 FP32 普通卷积计划，对输入梯度工作区设置 512 MiB 上限。并通过纯 C++ 环境变量 `INFINI_CUDNN_VISION=deterministic|fast|off`（默认 `deterministic`）在单份二进制内运行时切换严格对齐、非确定性快速 cuDNN 与零 cuDNN 原生高速路径。框架负责张量分配、自动求导、激活、计数器、优化器、训练和检查点。自研 depthwise 实现继续使用 CUDA kernel。
5. **许可说明**：Frontend 和 cuDNN 运行库分别遵循各自的上游许可，仓库不分发 NVIDIA 库和头文件。
6. **启用方式**：仅 `USE_CUDA=ON` 且 `USE_CUDNN_VISION=ON` 时链接 cuDNN，默认关闭。实测使用 cuDNN 9.17 / 9.20。PyTorch 仅用于离线对照、诊断和基准测试。

---

### 参考资源 #6

1. **名称**：oneDNN 3.7.1、Intel MKL 2021.1.1 与 SLEEF 3.5.1（可选 CPU 数学库）。
2. **链接**：<https://github.com/oneapi-src/oneDNN>、<https://www.intel.com/content/www/us/en/developer/tools/oneapi/onemkl.html>、<https://github.com/shibatch/sleef>。
3. **使用范围**：oneDNN 的 FP32 卷积、反向与布局转换，MKL CBLAS 的 SGEMM，以及 SLEEF 的八路 `exp` 和 `log`。基于逐层误差和独立数值对照选择小卷积路径、归约分块、乘加顺序与抵消保护。
4. **自行实现的部分**：张量和内存布局适配、算子调度、分组与偏置处理、BN 统计量和反向、全局池化、分类层偏置归约、交叉熵、自动求导与训练流程。未引入 PyTorch 的内核源码、二进制或运行时调用。默认实现不依赖上述三项库。
5. **许可**：oneDNN 为 Apache-2.0，SLEEF 为 Boost Software License 1.0，Intel MKL 依其发行包许可使用。仓库不分发第三方库或头文件。
6. **启用方式**：显式指定 `USE_ONEDNN_VISION=ON`，所需头文件、动态库和运行参数见 `README.md`。测试使用独立构建的 oneDNN、GNU OpenMP 和 LP64 接口。
