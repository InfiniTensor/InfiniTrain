# 参考资源说明（REFERENCE.md）

> 对应 `HONOR_CODE.md` 情况 2：本次提交参考了外部开源代码、框架实现、文档与论文，以下逐条如实披露。
> 参赛成员：张乐行（GitHub ID：`bluemoon-o2`）、朱祖阳（GitHub ID：`keynary`）；赛题：2026 秋季启元人工智能大赛训练系统赛道 `T2-2-2`（InfiniTrain 小型视觉模型训练支持）。
> 本文件覆盖提交 `feat(vision): add CIFAR-10 training support` 涉及的 `infini_train/`、`example/cifar10/`、`tests/`、`CMakeLists.txt` 与 `docs/cv_*.md`。

---

## 参考资源 1：InfiniTrain 基线仓库

1. **名称**：InfiniTensor/InfiniTrain 既有训练框架与公共接口
2. **链接**：<https://github.com/InfiniTensor/InfiniTrain>（本地基线 `master` 提交 `bf8d208`）
3. **参考的具体内容**：
   - 既有 `Tensor`、`Module`、`Autograd`、`Optimizer`、`DataLoader`、`Checkpoint`、`DistributedDataParallel`、`Dispatcher`、CPU/CUDA runtime 与 kernel 目录组织；
   - 复用而非重写的组件：`Linear`、`CrossEntropyLoss`、`SGD`、`Checkpoint` 保存/加载框架、DDP reducer / `FinalizeModelGrads` / `no_sync`、数据处理线程池与测试框架（GTest/CTest）；
   - 既有代码风格、格式与静态检查配置（`.clang-format`、`.clang-tidy`、`scripts/`、`.skills/`）。
4. **本人对参考内容的修改与优化说明**：
   - 在既有抽象上新增视觉算子、Module 训练/评估模式与 buffer 语义、`Conv2d`/`BatchNorm2d`/`MaxPool2d`/`AdaptiveAvgPool2d`/`ReLU`/`ReLU6`/`Flatten` 及其 CPU/CUDA 前反向；
   - 新增 `example/cifar10/` 的 CIFAR-10 数据读取、ResNet-18 / MobileNetV2 网络、训练/评估/Checkpoint/续训/DDP/AMP 入口与对标工具；
   - 为视觉训练扩展 `TrainerState::rng_state`、checkpoint 优化器状态识别、DDP buffer broadcast 与 AMP autocast 路径，并补充对应单测；
   - 既有 GPT-2 / LLaMA3 / MNIST 公共接口保持不变。
5. **开源协议**：MIT（保留原仓库 LICENSE 与版权声明）。
6. **其他说明**：未修改 vendor/third_party 库源码；新增算子接口遵循仓库既有命名与分层方式。

## 参考资源 2：PyTorch 与 torchvision（语义参考、数值 oracle 与参考实现）

1. **名称**：PyTorch `torch.nn` / `torch.optim` / `torch.distributed` 与 torchvision ResNet / MobileNetV2 实现
2. **链接**：
   - PyTorch <https://github.com/pytorch/pytorch>；文档 <https://docs.pytorch.org/docs/stable/>
   - torchvision <https://github.com/pytorch/vision>
   - 本地对照版本：PyTorch `2.13.0+cu130`（CUDA 对齐）与 `2.16.0+cpu`（CPU 对齐；测试环境另含 PyTorch 2.8.0 / 2.6.0 的运行记录）
3. **参考的具体内容**：
   - 语义与 API 对照：`torch.nn.Conv2d`（weight 布局 `[out, in/groups, kh, kw]`、stride/padding/bias/groups）、`BatchNorm2d`（training/eval、running mean/var、无偏 running variance 更新）、`MaxPool2d`（argmax 反传）、`AdaptiveAvgPool2d(1)`、`ReLU`/`ReLU6`、`Flatten`、`CrossEntropyLoss`、`SGD`（momentum、weight decay、cosine LR）、`Module.train()/eval()`、`state_dict` buffers、`DistributedDataParallel` 梯度同步与 buffer broadcast；训练态 BN 使用有偏方差归一化、running variance 使用 `n/(n-1)` 校正（`infini_train/src/kernels/cpu/batchnorm.cc` 注释中明确引用 PyTorch native batch norm 分解）；
   - 网络结构与初始化：torchvision ResNet-18（CIFAR 3×3 stride-1 stem、BasicBlock、projection shortcut、GAP、10 类分类头）与 MobileNetV2（width_mult=1.0、17 个 inverted residual block、depthwise 3×3、ReLU6、残差连接）；Kaiming normal fan_out、BN weight=1/bias=0、分类器权重 `N(0,0.01)`、ResNet block 第二个 BN weight 初始化为 0；
   - 数据与增强：CIFAR-10 mean/std Normalize、padding=4 随机裁剪、水平翻转；
   - PyTorch 侧仅作为参考 oracle 与性能对照：`example/cifar10/export_torch_weights.py`、`align_torch_networks.py`、`compare_network_errors.py`、`bench_torch_train.py` 以及测试中的硬编码参考数值；C++ 训练链路不链接 PyTorch。
4. **本人对参考内容的修改与优化说明**：
   - 以 C++ 在 InfiniTrain 的 Tensor / Module / Autograd / Dispatcher / Optimizer 体系内独立实现全部算子、CPU im2col + Eigen/oneDNN 卷积、CUDA cuDNN v8 与自写 depthwise 卷积、BN/池化/激活 kernel、网络定义、CIFAR-10 binary 读取器、增强 RNG、Checkpoint、DDP 与 FP16/BF16 AMP；
   - 按 PyTorch 语义编写权重导入/导出与逐项数值对齐脚本，用于验证 forward logits、loss、梯度、运行统计和优化器步；未在运行时 fallback 到 PyTorch；
   - 未复制 PyTorch/torchvision 源码；仅按公开文档、接口和模型结构独立重写。
5. **开源协议**：PyTorch BSD-3-Clause；torchvision BSD-3-Clause。
6. **其他说明**：`docs/cv_pytorch_semantics.md` 记录了两者的语义对应、已覆盖范围、已知差异与参考链接。

## 参考资源 3：TensorPlay p10（CUDA 算法结构参考）

1. **名称**：TensorPlay p10 CUDA 算子实现（自研历史仓库 `bluemoon-o2/TensorPlay`）
2. **链接**：`bluemoon-o2/TensorPlay`（非公开自研仓库；未作为构建依赖引入）
3. **参考的具体内容**：
   - `p10/src/backend/cuda/cudnn/ConvV8Kernels.cu`：cuDNN v8 backend graph API 的 forward / dgrad / wgrad 构图、变体 pack 组织与按几何 shape 缓存 plan 的算法结构（对应 `infini_train/src/kernels/cuda/conv.cu` 文件头与第 223 行附近注释）；
   - `p10/src/backend/cuda/DepthwiseConv2dKernels.cu`：depthwise 卷积每线程处理相邻输出列、filter taps 驻留寄存器、模板化 tap 数与 stride 的向量化结构（对应 `conv.cu` 第 421 行附近注释）；
   - `p10/src/backend/cuda/norm/BatchNormNativeKernels.cuh`：per-channel Welford 统计及 warp/block 归并、Float2 双值反向归约 `(sum dY, sum dY*x_hat)`、独立反向 elementwise 阶段、running-stat fold 的 `n/(n-1)` 校正（对应 `infini_train/src/kernels/cuda/batchnorm.cu` 文件头注释）；
   - `p10/src/backend/cpu/norm/` 的 `_batch_norm_helper` 分解：有偏方差归一化 + 无偏方差更新 running stats（对应 `infini_train/src/kernels/cpu/batchnorm.cc` 第 26 行附近注释）。
4. **本人对参考内容的修改与优化说明**：
   - 将上述算法结构改写为 InfiniTrain 的 `autograd::Function` + `Dispatcher` + CPU/CUDA kernel 分层，统一连续 NCHW FP32（以及训练入口覆盖的 CUDA FP16/BF16）输入与 InfiniTrain `Tensor` 接口，不依赖 TensorPlay 运行时或数据结构；
   - cuDNN 普通卷积新增按 `(N,C,H,W,K,stride,pad,groups,dtype)` 的 plan/workspace 缓存与独立 depthwise 路径（cuDNN graph frontend 无 groups 属性）；depthwise 增加小 spatial stride-2 前向特化，并将权重梯度改为按 PyTorch block reduction 顺序的 warp-per-batch 归约以实现 CUDA 逐元素对齐；
   - BatchNorm CUDA 的 NCHW FP32 training 前反向直接调用 cuDNN `BatchNormalizationForwardTrainingEx`/`BackwardEx` 以匹配 PyTorch CUDA；其余 dtype/layout 与 eval 按 shape/layout 特化：NCHW 小 `S=N*H*W` 走每通道单 warp 路径（无 block merge），大 `S` 走分块 Welford + split-K，另提供 channels-last 路径；配合 `cuda_guard_impl.cc` 配置原生 stream-ordered 内存池释放阈值（`cudaMemPoolAttrReleaseThreshold = UINT64_MAX`）避免每步重复向系统申请/释放显存；
   - 补充 CPU 路径、PyTorch 数值对齐、单元测试、AMP 兼容与性能对比；无法独立重建的优化前后历史数据已在 `docs/cv_performance.md` 中注明局限。
5. **开源协议**：Apache-2.0（`TensorPlay/LICENSE`）。
6. **其他说明**：未引入 TensorPlay 仓库代码到构建依赖。

## 参考资源 4：基础库与构建依赖（Eigen、oneDNN、cuDNN、cuBLAS/CUB/NCCL）

1. **名称**：Eigen、oneDNN、NVIDIA cuDNN / cuDNN frontend、cuBLAS、CUB、NCCL 等框架既有或环境提供的基础库
2. **链接**：
   - Eigen <https://gitlab.com/libeigen/eigen>（仓库 `third_party/eigen` 子模块）
   - oneDNN <https://github.com/uxlfoundation/oneDNN>
   - NVIDIA cuDNN <https://developer.nvidia.com/cudnn> 与 cudnn-frontend <https://github.com/NVIDIA/cudnn-frontend>
   - CUB / NCCL 随 CUDA/NCCL 环境或 InfiniTrain 既有依赖提供
3. **参考的具体内容**：
   - CPU 卷积：`infini_train/src/kernels/cpu/conv.cc` 通过可选 oneDNN（`USE_DNNL`）或 Eigen GEMM 执行 im2col / grouped 卷积与前反向；
   - CUDA 普通卷积：`conv.cu` 通过 cuDNN v8 backend graph API（`cudnn_frontend`）构建 forward、input gradient（dgrad）、weight gradient（wgrad）plan；相关 handle/plan/workspace 缓存由本实现编写；
   - 既有 `tensor.cc` / 通用 kernel 复用 Eigen、CUB、cuBLAS、NCCL 等基础设施；`USE_CUDNN`、`USE_DNNL` 构建选项为本提交新增。
4. **本人对参考内容的修改与优化说明**：
   - 仅调用上述库的公开 API，不修改库源码、不复制库实现；CMake 中新增可选探测/链接开关与 RTX 5090 `sm_120` 架构配置；
   - cuDNN 的图构建、变体 pack、plan 缓存、workspace 生命周期与错误处理为本实现独立编写（算法结构见参考资源 3）；
   - oneDNN 仅在可用时启用，缺失时回退 Eigen。
5. **开源协议**：Eigen MPL-2.0；oneDNN Apache-2.0；cuDNN 按 NVIDIA 软件许可协议使用；cudnn-frontend MIT；CUB/NCCL 按其随附许可使用；均未再分发。
6. **其他说明**：比赛环境无 cuDNN 时可通过 `USE_CUDNN=OFF` 构建，此时普通卷积自动切换至零 cuDNN 的 `im2col + cuBLAS GEMM`（含 1×1 零拷贝路径）回退实现，depthwise 卷积、BatchNorm、池化与激活均走自写 CUDA kernel。

## 参考资源 5：CIFAR-10 数据集与经典论文

1. **名称**：CIFAR-10 数据集；ResNet 与 MobileNetV2 论文
2. **链接**：
   - CIFAR-10 <https://www.cs.toronto.edu/~kriz/cifar.html>（Alex Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009）
   - Deep Residual Learning <https://arxiv.org/abs/1512.03385>
   - MobileNetV2 <https://arxiv.org/abs/1801.04381>
3. **参考的具体内容**：
   - CIFAR-10 binary 数据格式（`data_batch_*` / `test_batch`、10000×3072 uint8 + labels）、50000 训练 / 10000 测试划分、3×32×32 输入与 10 类标签；
   - ResNet BasicBlock / 残差连接 / projection shortcut 与 MobileNetV2 InvertedResidual（expand 1×1 → depthwise 3×3 → project 1×1、stride=1 残差）的结构思想；
   - 标准 CIFAR-10 归一化均值/方差与 random crop padding=4 + horizontal flip 基准增强。
4. **本人对参考内容的修改与优化说明**：
   - `example/cifar10/dataset.{h,cc}` 与 `prepare_cifar10.py` 由本人独立编写 C++ 读取与 Python 转换脚本；数据未提交仓库，脚本不包含外部权重；
   - `example/cifar10/models.{h,cc}` 按赛题规定与 torchvision 配置独立实现网络结构与初始化；
   - 训练、评估、Checkpoint、DDP、AMP 流程均为本实现。
5. **开源协议**：CIFAR-10 数据集按原发布方使用条款；论文为公开学术文献；本项目未再分发数据集或论文内容。
6. **其他说明**：无。

## 参考资源 6：赛题材料、模板与其他公开文档

1. **名称**：2026 秋季人工智能大赛训练系统赛道赛题文档、赛程规则与荣誉守则模板
2. **链接**：本地存档 `InfiniTrain训练赛/2026秋季人工智能大赛-InfiniTrain小型视觉模型训练支持.md`、`赛程与规则.md`；诚信守则模板 <https://oss.infinitensor.com/prod/courses/spring2026/HONOR_CODE.md>
3. **参考的具体内容**：
   - 赛题功能范围、数值对齐阈值表、性能参考目标、提交与报告要求；
   - 分支/PR 命名规范与 `HONOR_CODE.md` / `REFERENCE.md` 填写要求；
   - 诚信守则模板文本（由春季模板适配为秋季版本并署名）。
4. **本人对参考内容的修改与优化说明**：
   - 按赛题要求实现并整理 `docs/cv_*.md` 设计、语义、对齐与性能文档；按模板填写本仓库根目录 `HONOR_CODE.md` 与本文件；
   - 赛题要求中的性能、精度、测试数据均来自本人实际运行记录，未抄录其他参赛者结果。
5. **开源协议**：赛事方材料，不适用开源协议。
6. **其他说明**：无。

---

## 独立完成声明

除上述明确列出的参考资源外，本次提交的视觉算子、Module/Buffer 语义、网络定义、CIFAR-10 数据读取与增强、训练/评估/Checkpoint/DDP/AMP 入口、CPU/CUDA kernel 改写、测试与文档均为本团队成员（张乐行，GitHub ID：`bluemoon-o2`；朱祖阳，GitHub ID：`keynary`）在比赛期间独立设计、编写和整理完成。未复制其他参赛选手的代码或方案，未接受第三方代码支持。所参考的开源实现仅用于理解语义、核对接口与算法结构，并已在代码注释和本文档中标注；所有测试、精度与性能数据均来自本地或赛题提供硬件的实际运行。
