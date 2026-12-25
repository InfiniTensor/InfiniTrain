# 参考资源说明（REFERENCE）

本文档依据《2026 秋季启元人工智能大赛诚信守则（Honor Code）》第二条“情况2：有参考外部开源代码及相关资源”的要求，完整、真实披露本赛题（赛题号：`T2-2-2`，`InfiniTrain 小型视觉模型训练支持`）开发过程中参考的所有外部开源项目、技术文档、学术论文与公开数据集规范。

---

## 参考资源 1：PyTorch & TorchVision（算子数学语义、自动混合精度策略与模型拓扑参考）

1. **参考开源项目/资源名称**：PyTorch & TorchVision
2. **参考资源链接**：
   - `https://github.com/pytorch/pytorch`
   - `https://github.com/pytorch/vision`
3. **参考的具体内容**：
   - 参考 `torch.nn.Conv2d`、`torch.nn.BatchNorm2d`、`torch.nn.MaxPool2d`、`torch.nn.AdaptiveAvgPool2d`、`torch.nn.Linear`、`torch.nn.CrossEntropyLoss`、`torch.optim.SGD`（含 coupled L2 weight decay 与 momentum 递推顺序）及 `torch.optim.lr_scheduler.CosineAnnealingLR` 的数学公式定义与边界语义。
   - 参考 PyTorch 自动混合精度（`torch.amp.autocast`）对 `BatchNorm2d` 的半精度直通策略（保留 `FP16`/`BF16` 激活直通，同时维持 `FP32` master `weight`/`bias`/`running_mean`/`running_var`）。同时查阅了 `aten/src/ATen/native/cudnn/BatchNorm.cpp` 的 cuDNN 批归一化模式选择逻辑：上游 PyTorch 按训练状态、张量形状及内存排布资格选择 `CUDNN_BATCHNORM_SPATIAL_PERSISTENT` 与 `CUDNN_BATCHNORM_SPATIAL`，**并非**由 `torch.backends.cudnn.deterministic` 开关驱动。
   - 参考 `torchvision/models/resnet.py` 与 `torchvision/models/mobilenetv2.py` 的残差/倒残差块拓扑与 `_make_divisible` 通道宽度缩放（`--width_mult`）规则，并按赛题规范适配 CIFAR-10（`3x32x32`）输入尺度。
   - Python 验证脚本（`scripts/pytorch_ref/`）中使用 PyTorch 生成离线 `.itbin` 黄金对拍基准数据及吞吐对照基线。核心训练框架与 `cifar10` C++/CUDA 运行时零外部深度学习框架依赖。
4. **本人对参考内容的修改与优化说明**：
   - 在 `InfiniTrain` 原生 C++20/CUDA 框架下独立设计并实现了上述视觉算子的 CPU/CUDA 前反向核函数、`infini_train::autograd::Function` 图节点（见 `infini_train/include/autograd/function.h`）、`nn::Module` 参数与 `Buffer` 分离管理、递归 `Train()`/`Eval()` 状态切换、`AutocastGuard` 半精度直通 `BatchNorm2d`、多类型元素级广播与保值混合类型比较、完整 RNG + Optimizer + LR Scheduler + BN 统计量 Checkpoint，以及 2-GPU NCCL DDP 训练闭环。
   - `infini_train/src/kernels/cuda/batchnorm.cu` 中的 `GetPersistentBnPolicy()` 为本人独立设计的 InfiniTrain 工程策略：常规训练与吞吐评测默认启用 `CUDNN_BATCHNORM_SPATIAL_PERSISTENT`；当 `INFINITRAIN_DETERMINISTIC` 显式设为非 `"0"` 值时切换至 `CUDNN_BATCHNORM_SPATIAL`，以消除 `bs >= 8` 下多 CTA 原子归约造成的确定性黄金对拍偏差；同时提供 `INFINITRAIN_CUDNN_BN_PERSISTENT` 最高优先级显式覆盖及前反向执行模式 `int` 溯源返回。`example/cifar10/main.cc` 仅在位级验证模式（`align`/`verify_ckpt`/`ddp_verify_grad`）且 `INFINITRAIN_DETERMINISTIC` 未设置/为空时默认注入 `"1"`，而 `scripts/pytorch_ref/check_train_resume.py` 在子进程环境变量中默认注入 `"1"`；`train`/`eval`/`benchmark` 模式默认保持非确定性高性能路径。
   - 分布式与切片路径增强：`infini_train/src/kernels/cpu/slice.cc` 按 `kDataTypeToSize` 与 `std::memcpy`/`std::memset` 通用字节语义支持全数据类型切片（修复 `kINT64` 标签在 DDP 分片中截断的问题）；`example/cifar10/main.cc` 在 `InitAllEnv` 前对单设备模式（`align`/`eval`/`verify_ckpt`）强制隔离为单卡/单 rank 环境（`nthreads=1`、`WORLD_SIZE=LOCAL_WORLD_SIZE=1`、`RANK=LOCAL_RANK=0`），仅在 `ddp_verify_grad` 且对应环境变量未设置/为空时默认注入 `INFINITRAIN_CUDNN_FWD_ALGO=1`、`INFINITRAIN_CUDNN_BWD_DATA_ALGO=1`、`INFINITRAIN_CUDNN_BWD_FILTER_ALGO=1`（直接 GEMM，避免 Blackwell cuDNN 9.17 在单卡全批 `N=8` eval 与双卡每卡 `N=4` DDP 间切换 Winograd 与隐式 GEMM 带来算法差异；实测 `eval_max_abs = 1.006e-7` RN18 / `9.313e-10` MBV2；`train`/`benchmark`/`align`/`verify_ckpt` 不受影响），并在 `--mode=benchmark` 中支持多卡 NCCL DDP 同步计时（`std::chrono::steady_clock` + 慢卡尾部同步栅栏置于计时结束前 + 每进程单次 `Profiler` 汇总，配合 `Profiler::SetTag` 加锁与主线程预初始化 `ProcessGroupFactory::Instance`）。
5. **参考资源的开源协议类型**：BSD-3-Clause License
6. **其他需要补充说明的信息**：仅参考公开数学语义、API 行为规范与标准网络结构定义，未直接复制粘贴 PyTorch/ATen 或 TorchVision 源码实现。

---

## 参考资源 2：NVIDIA cuBLAS & cuDNN 官方开发文档

1. **参考开源项目/资源名称**：NVIDIA cuBLAS & cuDNN Developer Guide
2. **参考资源链接**：
   - `https://docs.nvidia.com/cuda/cublas/`
   - `https://docs.nvidia.com/deeplearning/cudnn/latest/`
3. **参考的具体内容**：
   - 参考 cuDNN 卷积接口与算法启发式搜索文档：`cudnnMathType_t`（`CUDNN_TENSOR_OP_MATH` / `CUDNN_FMA_MATH` / `CUDNN_DEFAULT_MATH`）、`cudnnGetConvolution*Algorithm_v7`、`cudnnFindConvolution*AlgorithmEx` 实测自动调优及工作区限制机制。
   - 参考 cuDNN 批归一化接口文档：`cudnnBatchNormalizationForwardTraining`、`cudnnBatchNormalizationForwardInference`、`cudnnBatchNormalizationBackward`、`CUDNN_BATCHNORM_SPATIAL`、`CUDNN_BATCHNORM_SPATIAL_PERSISTENT`、半精度输入输出搭配 `FP32` 统计参数要求及 `CUDNN_STATUS_NOT_SUPPORTED` 返回语义。
   - 参考 cuBLAS 官方文档中 `cublasGemmEx`、`cublasGemmStridedBatchedEx`（`CUBLAS_COMPUTE_32F`）与 `cublasSgemv` 的列主序与行主序等价变换公式。
4. **本人对参考内容的修改与优化说明**：
   - 结合 `InfiniTrain` 的设备守卫、流与句柄生命周期及内存池，在 `infini_train/src/kernels/cuda/conv.cu` 中实现了：
     - 大显存自适应默认 cuDNN 工作区上限（`CudnnWorkspaceLimit`）：`<= 17 GiB` 显存保持 `clamp(totalGlobalMem / 4, 64 MiB, 1024 MiB)`（T4 上为 `1,024 MiB`），`> 17 GiB` 显存按 `clamp(totalGlobalMem / 8, 1024 MiB, 4096 MiB)` 缩放（上限 `4,096 MiB`；官方 RTX 5090 `33,711,521,792` 字节显存按 `total/8` 实得 `4,213,940,224` 字节 / `4,018.73 MiB`），仍支持 `INFINITRAIN_CUDNN_WORKSPACE_MB`（`[0, 4096]`）最高优先级覆盖；
     - 对称确定性默认（`RequireDeterministicEnv()` 在未设置/空/`"0"` 时返回 `false`）与 `UseCudnnBenchmarkEnv()` 驱动的 `cudnnFindConvolution*AlgorithmEx` 自动调优器（`2 * ALGO_COUNT` 候选数组、`cudaMallocAsync` 可恢复 OOM 阶梯退让 `try_bytes - 1`、不可变引用计数 `CudnnDirectionConfig` 消除多线程描述符竞争、严格确定性不降级、FP16/BF16 Tensor-Op 优先且显式 `preferred >= 0` 跨 mathType 优先匹配）；
     - `ConvBackend::kAuto` 下 `3x3` 逐通道（depthwise）卷积自动走专用自研 CUDA 快速路径（`ShouldUseAutoDepthwise3x3FastPath`），对齐 PyTorch 的派发语义（显式 `--conv_backend=cudnn` 仍保持纯 cuDNN）；
     - `strict_fp32_fma` 候选过滤（防止 `sm_80+` 误选 TF32）与 `CUDNN_TENSOR_OP_MATH` 半精度 Tensor Core 启用。
   - 在 `infini_train/src/kernels/cuda/batchnorm.cu` 中实现了：进程级按设备互斥保护的 `BatchNormDescriptors` 描述符缓存（每设备上限 `512`，消除每步百余次描述符创建/销毁开销）与仅缓存不支持项的 `UnsupportedPersistentBnCache`（上限 `512`）；每次尝试 `SPATIAL_PERSISTENT` 前均无条件执行 `stat_backup` 异步备份 `running_mean`/`running_var`，仅在 **`CUDNN_BATCHNORM_SPATIAL_PERSISTENT` 训练前向尝试**返回 `CUDNN_STATUS_NOT_SUPPORTED` 时从备份回滚并降级至 `CUDNN_BATCHNORM_SPATIAL`（成功时直接释放备份而不回写），后续 `CUDNN_BATCHNORM_SPATIAL` 训练前向与 `cudnnBatchNormalizationForwardInference` 推理调用均直接通过 `CUDNN_CHECK` 校验错误；`BatchNorm2dBackward` 在描述符初始化或 cuDNN 反向执行遇到 `CUDNN_STATUS_NOT_SUPPORTED` 时回退至自研 CUDA 反向核函数，其余错误状态同样通过 `CUDNN_CHECK` 立即终止；被禁用梯度路径使用流有序 scratch buffer；并实现 `INFINITRAIN_DETERMINISTIC` 对齐策略与 `0`/`1`/`2` 前反向执行模式溯源返回。
   - 在非 cuDNN 路径中独立封装了 `im2col + cuBLAS GEMM`、专用 Depthwise Conv2d CUDA Kernel 及三向（前向、`dX`、`dW`）Winograd 批量 GEMM 调用（见参考资源 3），并完成了双路径精度对齐与吞吐对比评测。
5. **参考资源的开源协议类型**：NVIDIA Proprietary Documentation（官方赛题明确允许调用 cuBLAS / cuDNN 并在文档中声明）
6. **其他需要补充说明的信息**：`scripts/vision_match_cudnn.sh` 用于离线黄金对拍、匹配 cuDNN 的 CTest/Checkpoint 校验及 3 轮匹配 FP32 吞吐评测（`scripts/vision_matched_benchmark.sh`）：其仅将子进程 `LD_LIBRARY_PATH` 绑定到与 PyTorch 相同的 `libcudnn.so`，并导出 `NVIDIA_TF32_OVERRIDE=0`、`INFINITRAIN_ALLOW_TF32=0` 与 `INFINITRAIN_DETERMINISTIC=1`，不改变 C++/CUDA 核心实现逻辑。

---

## 参考资源 3：Winograd 快速卷积算法论文（Lavin & Gray, CVPR 2016）

1. **参考开源项目/资源名称**：Andrew Lavin & Scott Gray, *Fast Algorithms for Convolutional Neural Networks* (CVPR 2016)
2. **参考资源链接**：
   - `https://arxiv.org/abs/1509.09308`
3. **参考的具体内容**：
   - 参考论文中二维 $F(2 \times 2, 3 \times 3)$ Cook–Toom / Winograd 卷积算法的标准变换矩阵 $G$、$B^T$、$A^T$ 以及变换域逐元素乘累加（转为 16 组批矩阵乘）的数学原理。
4. **本人对参考内容的修改与优化说明**：
   - 在 `infini_train/src/kernels/cuda/conv.cu` 中从零独立实现了 CUDA 核函数 `WinogradFilterTransform3x3Kernel`、`WinogradInputTransform3x3Kernel`、`WinogradOutputTransform3x3Kernel`、`WinogradGradTransform3x3Kernel`、`WinogradWeightOutputTransform3x3Kernel` 以及调度入口 `TryRunWinograd3x3`、`TryRunWinograd3x3BackwardWeight`：
     - 完整支持 `stride=1, pad=1, dilation=1, groups=1` 的 $3 \times 3$ 标准卷积**三向**加速：前向（含 bias 融合）、输入梯度反向 `dX`（融合卷积核 180 度旋转与输入/输出通道转置）与权重梯度反向 `dW`（$A \cdot \mathrm{d}y \cdot A^T$ 变换后分批累加 $V^T Y$ 并执行 $G^T M G$ 逆变换）；
     - 变换域中间缓冲 `U`、`V`、`Y`、`M` 统一采用 `FP32` 精度计算与存储，避免 `FP16`/`BF16` 输入在变换域溢出，并将 `batch_count=16` 的批矩阵乘交给 `LaunchGemmSafe`（底层调用 `cublasGemmStridedBatchedEx`）；
     - 引入溢出检查的张量字节边界与 `SizeInBytes()` 校验，以及 `kMaxCustomConvWorkspaceBytes = 320 MiB` 的自定义卷积工作区上限，超限或不支持形状安全回退至 `im2col + GEMM`。
5. **参考资源的开源协议类型**：公开学术论文（arXiv 预印本 / CVPR 2016 论文公式参考）
6. **其他需要补充说明的信息**：未参考任何第三方 Winograd CUDA 源码仓库（如 cuDNN 私有实现或外部开源算子库代码）。

---

## 参考资源 4：视觉骨干网络论文与 CIFAR-10 数据集规范

1. **参考开源项目/资源名称**：
   - Kaiming He et al., *Deep Residual Learning for Image Recognition* (CVPR 2016)
   - Mark Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks* (CVPR 2018)
   - Alex Krizhevsky, *Learning Multiple Layers of Features from Tiny Images* (CIFAR-10 Binary Format Specification)
2. **参考资源链接**：
   - `https://arxiv.org/abs/1512.03385`
   - `https://arxiv.org/abs/1801.04381`
   - `https://www.cs.toronto.edu/~kriz/cifar.html`
3. **参考的具体内容**：
   - `ResNet-18` 基础残差块结构与 `MobileNetV2` 倒残差/线性瓶颈结构设计。
   - CIFAR-10 二进制文件（`data_batch_1..5.bin`、`test_batch.bin`）每条样本 `3073` 字节布局（`1 byte label + 3072 bytes CHW uint8`）。
4. **本人对参考内容的修改与优化说明**：
   - 使用原生 C++ 实现零第三方图像库依赖的 CIFAR-10 二进制数据集加载器、`RandomCrop(32, pad=4)`、`RandomHorizontalFlip(0.5)`、逐通道归一化，以及支持 2-GPU NCCL DDP 的无重叠确定性分片采样器（`example/cifar10/`）。
5. **参考资源的开源协议类型**：公开学术论文与公开科研数据集规范
6. **其他需要补充说明的信息**：无。
