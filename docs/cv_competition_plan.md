# 【2026 秋季人工智能大赛】InfiniTrain 小型视觉模型训练支持 — 开发计划

> 题目原文：`../2026秋季人工智能大赛-InfiniTrain小型视觉模型训练支持.md`
> 制定时间：2026-11-26
> 更新：比赛指定硬件双 RTX 5090 上的最终代码验收已完成（2026-12-19）：CUDA 对齐 48/48、单算子 45/45、20 epoch 真实 CIFAR 精度、单卡 compute-only PyTorch 对照、DDP 两个模型级正确性测试、固定全局 batch 强扩展与每卡 bs128 弱扩展均已实测；精度、吞吐、PyTorch 对照和 DDP 数据见 [`cv_performance.md`](cv_performance.md)。

## 一、总体思路

**以 InfiniTrain 为唯一代码底座；TensorPlay / PyTorch 只作为语义参考与数值对齐 oracle，不复制其代码。**

按 MVP 范围补齐视觉算子，用 ResNet-18 承担全链路验收，用 MobileNetV2 验证分组卷积。先把"框架层 → 算子层 → 网络层 → 训练层 → 对齐层"逐层打通，再在硬件到位后做吞吐调优。

## 二、阶段 0：硬件无关基础（已完成主线）

目标：在不依赖 5090 的前提下，建立可 review 的骨架和本地可跑的验证闭环。

1. **本地构建环境**
   - `git submodule update --init --recursive`
   - CPU-only 构建：`cmake -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DBUILD_TEST=ON .. && make -j`
   - 本地机器为 RTX 3090 / CUDA 13.0，可用于 CUDA 功能自测，但**不作为性能结论硬件**。
2. **CUDA 架构配置（已完成配置与离卡编译）**
   - `CMakeLists.txt` 提供 `INFINI_CUDA_ARCHITECTURES`，默认包含 `75;80;90;120`。
   - 当前 CUDA 13.0 编译数据库生成 `compute_120/sm_120`；整套目标构建并在 RTX 5090 实际加载运行。平台结果见后续报告。
3. **建立测试基线**
   - 跑通现有 GTest/CTest；初始登记 348 项（视觉对齐改造后扩展为 357 项），均通过或按定义跳过，确保后续改动不破坏现有模型构建与行为。
   - CI 目前只有 format / clang-tidy / IWYU，**不构建不跑测试**，本地验证必须自觉执行。

## 三、阶段 1：框架层与算子层（硬件无关）

### 1.1 Module 模式与状态管理

- 新增递归 `train() / eval()` 与 `training` 标志。
- 明确 `parameters_` 与 `buffers_` 语义：buffer 进 `StateDict()`、`To(Device)`、`To(DataType)`，但不进 Optimizer。
- 现有 `buffers_` 已用于 causal mask / RoPE，扩展为同时承载 BN running stats，注意不要破坏已有用途。

### 1.2 视觉算子（CPU + CUDA，前向 + 反向均接 Autograd）

| 算子 | MVP 范围 | 关键决策 |
|---|---|---|
| Conv2d | stride / padding / bias / groups=1 与 groups=in_channels；dilation=1 | CUDA 优先 cuDNN v8 frontend + plan cache；depthwise 走专用 kernel；CPU 用 im2col + Eigen/oneDNN。非连续输入统一 `contiguous()` 物化 |
| BatchNorm2d | training/eval 两态，eps/momentum 可配，running stats 作 buffer | 训练态用 batch 统计并 EMA 更新；推理态用 running stats；反向含 batch 统计量梯度 |
| MaxPool2d | 常规 2D 池化 | 保存 indices 用于反向 |
| AdaptiveAvgPool2d | `output_size=1`（GAP） | 可先只覆盖 GAP |
| ReLU / ReLU6 | 基础激活 | 与现有 Sigmoid/NewGELU/SwiGLU 并列 |
| Flatten | Tensor 方法已有 | 补 `nn::Flatten` 模块壳 |
| 残差 Add | Tensor `Add` 已有 | 补原地 `add_`，避免额外分配 |

**性能红线（来自实测，硬件无关的结论）**：

- InfiniTrain CPU Matmul 是标量三重循环（128×512×512 约 63 ms，比 TensorPlay 慢约 600×），**新算子不要复用这条路径**。
- CUDA 上 Add/Sigmoid 反向走通用 broadcast 路径，16 M 元素约 1.93 ms，TensorPlay 0.24 ms（约 8×）；LayerNorm 反向跨步访存 7.28 ms vs 0.28 ms（约 26×）。**连续输入必须有专用 fast path**。
- Fill 本身是带宽受限，两边持平（16 M 元素约 0.081 ms）；非连续输入先物化才是主要成本（4096² 转置物化约 2.3 ms）。CIFAR 尺寸下该成本可忽略，但必须在设计文档中说明策略。

### 1.3 单元测试

- 每个算子补 CPU 与 CUDA 的 forward/backward GTest，参数化 device（CPU 必跑，CUDA 可用时跑）。
- Module：参数/buffer 枚举、`train()/eval()` 递归、`StateDict` 往返。
- 有参数算子（Conv2d、BatchNorm2d）的梯度要能被 Optimizer 正常更新。

## 四、阶段 2：网络与训练（硬件无关）

1. **ResNet-18（验收模型）**：CIFAR 版配置，Stem、4 stage BasicBlock、projection shortcut、GAP、10 类分类头。
2. **MobileNetV2（能力验证）**：width_mult=1.0；Conv-BN-ReLU6、InvertedResidual（1×1 expand → 3×3 depthwise → 1×1 project）、stride=1 residual、GAP、分类头。
3. **结构配置单一来源**：两类网络与 PyTorch 对标脚本共用同一份 shape/初始化配置，避免逐层比对偏差。
4. **`example/cifar10/`**：binary/Python 格式读取、训练/测试划分、batch、Normalize、padding4 随机裁剪 + 水平翻转、CPU/CUDA 切换、Checkpoint、日志（epoch/step/lr/train loss/test loss/test acc/吞吐/峰值显存）。
5. **基准配置**：batch_size=128、epoch=20、FP32、3×32×32、SGD(momentum 0.9, wd 5e-4) + cosine lr 0.1。
6. **Checkpoint**：模型参数、Optimizer 状态、epoch/step、LR scheduler 状态、BN running stats、**新增 RNG 状态**；断点续训后参数与 BN 状态逐元素一致，曲线连续。
7. **DDP**：复用现有 reducer 与 `no_sync`；补 buffer broadcast；双卡分片索引校验（并集覆盖全量、两两无交集）。

## 五、阶段 3：对齐与报告（硬件无关）

1. PyTorch 对标脚本：结构与权重一致，可由 PyTorch 导出权重到 `example/cifar10/weights/`（`.safetensors` / `.bin`，不提交大文件）。
2. 对齐项：forward logits、loss、Conv/BN/Linear 参数梯度、一步 Optimizer 后参数、BN running stats、多 step loss；覆盖 batch 1/8/128、输入 32/64、stride/padding 组合、1×1 与 depthwise、两种 BN 模式、Checkpoint 加载、CPU/CUDA。
3. 报告按阈值表逐项填**实际数值**（max_abs / 相对 L2 / 均值 / 分位数），不写"通过"；未达标给根因分析与实测分布。
4. 设计文档：算子 CPU/CUDA 实现与反向推导、网络 shape、BN 状态与 Checkpoint、DDP 适配、非连续输入处理。
5. 行为分析：与 PyTorch 的语义对应关系、已对齐/未对齐范围、可扩展方向。

## 六、阶段 4：5090 实测与调优（最终代码主线已完成，扩展项继续）

> 双 RTX 5090 已到位。ResNet-18 / MobileNetV2 的指定卡最终代码对齐、20 epoch 精度（含 3 seed 方差）、吞吐、PyTorch 对照、DDP 正确性与强弱扩展、AMP 独占吞吐复测以及 CPU 端到端 20 epoch 精度均已完成；指定 5090 Nsight 硬件计数器因容器权限 `ERR_NVGPUCTRPERM` 实测受阻并已记录，自写卷积算法候选仍在可选探索范围。

1. [x] RTX 5090 实际加载并执行 sm_120 二进制；环境记录 GPU / 驱动 / CUDA / cuDNN 与 topology。
2. [x] ResNet-18 与 MobileNetV2 的 CUDA 20 epoch 最终代码精度均过门槛（91.06% / 86.59%）。
3. [x] 指定平台最终代码性能、PyTorch 对照、batch 曲线、显存、CUDA 48/48 对齐、单算子 45/45 和双卡 DDP 正确性/强弱扩展结果已写入 [`cv_performance.md`](cv_performance.md)。
4. [x] ResNet-18 与 MobileNetV2 的 CPU 20 epoch 精度验收已完成：ResNet-18 91.32%，MobileNetV2 85.93%。
5. [x] MobileNetV2 DDP 正确性与性能：5090/4090 两个模型级 DDP 测试通过；最终代码固定全局 batch 强扩展 5090 为 ResNet-18 2.14× / MobileNetV2 1.51×，4090 为 ResNet-18 1.77× / MobileNetV2 1.51×；每卡 bs128 弱扩展 5090 为 1.95× / 1.96×，4090 为 1.94× / 1.92×，全部达到 ≥1.5×。
6. [x] 加分项已完成：最终代码 3 个数据增强 seed 的 20 epoch 精度方差、最终代码 AMP（FP16/BF16/FP32）独占吞吐 3 次复测；[ ] 指定 5090 Nsight 硬件计数器尝试后确认受限容器 `ERR_NVGPUCTRPERM`（记录 `rtx5090-ncu-permission.log`）；[ ] 对齐后 5090 卷积算法候选（im2col/Winograd/implicit-GEMM）对照仍为可选未完成项。

## 七、当前立即可执行清单

- [x] 初始化子模块并完成构建（3090 CUDA 构建：`/tmp/opencode/infini-build-cuda-test`，sm86）
- [x] 跑通现有 GTest/CTest 基线（320/320 通过；改造后 332/332 通过）
- [x] Module `train()/eval()` + buffer 语义改造（含 `RegisterBuffer` / `NamedBuffers`）
- [x] BatchNorm2d（含 running stats、state_dict、train/eval 两态、CPU+CUDA 对齐 PyTorch）
- [x] BN CUDA 多 shape / 多 layout 特化（NCHW split-K、NHWC channels-last、Welford/Float2 算法移植）
- [x] 本机性能对齐基准与框架级性能修复（见下）
- [x] Conv2d groups=1（CPU im2col+Eigen GEMM；CUDA cuDNN v8 graph + plan cache）
- [x] Conv2d groups=in_channels / depthwise（手写 CUDA kernel；CPU 通用 groups 路径）
- [x] 补齐 Pool / ReLU / ReLU6 / GAP / Flatten / 残差 Add（CPU+CUDA，PyTorch 参考值对齐）
- [x] ResNet-18 网络定义 + 1 epoch CIFAR 冒烟（合成数据，CUDA 实测）
- [x] MobileNetV2 + depthwise 正确性单测（网络+算子）
- [x] Checkpoint RNG 状态 + 断点续训验证（TrainerState::rng_state 持久化）
- [x] DDP 双卡分片索引校验（2-rank 分片覆盖全部样本）
- [x] DDP 训练入口（`example/cifar10/main.cc` `--nthread_per_process`）：多线程/多进程数据并行、梯度 all-reduce、`FinalizeModelGrads`、测试指标跨 rank 聚合、rank 子目录 Checkpoint
- [x] DDP buffer broadcast（`DistributedDataParallel::BroadcastBuffers`，配置项 `broadcast_buffers` 默认开启，PyTorch 语义）：每个 forward 从 rank 0 广播 BN running stats
- [x] DDP 梯度同步 vs 单卡一致性测试（`tests/distributed/test_ddp_grad_sync.cc`，2-rank，梯度逐元素 ≤1e-5、buffer 广播一致；<2 GPU 自动 skip）
- [x] 共享权重 ResNet-18 / MobileNetV2 全网络 CPU+CUDA logits、loss、输入/参数梯度对照与分位数误差表（`docs/cv_network_alignment.md`；代表性 batch=2、32×32 eval case 达标，算子/BN 边界由 CPU+CUDA 单测覆盖）
- [x] PyTorch 权重导出（`example/cifar10/export_torch_weights.py`；输出框架原生 `.bin`，训练入口 `--weights` 可加载）
- [x] PyTorch 视觉模块语义分析与报告（`docs/cv_pytorch_semantics.md`；覆盖映射、差异、边界、测试证据与复现方式）
- [x] CUDA FP16/BF16 混合精度训练功能（ResNet18、MobileNetV2 各两步反向与参数更新 smoke；静态 FP16 loss scale；两个模型 20 epoch 精度与吞吐记录见 `cv_performance.md`；最终代码 AMP 独占设备吞吐已 3 次复测，见 `cv_performance.md` 文首与 `rtx5090-amp-exclusive.log`）
- [x] CMake 默认架构含 sm_120；CUDA 13.0 全目标构建并在 RTX 5090 实际加载运行
- [x] 本轮重建全部目标并运行 357 项 CTest：345 CPU 标签、12 CUDA 标签；串行全量 **100% tests passed, 0 tests failed out of 357**（329 项通过、28 项按定义跳过，含 8 个仅在 CUDA 设备实例执行的视觉 kernel 用例在 CPU 实例中按定义跳过）；`-j 8`/`-j 4` 并发下 CUDA 测试偶发超时，单独/串行重跑均通过
- [x] CPU CIFAR-10 端到端 20 epoch 精度：ResNet-18 达到 91.32%，MobileNetV2 达到 85.93%
- [x] 扩展完整网络数值对齐矩阵（48 组配置 × CPU/CUDA 共 96 case）与 45 组单算子矩阵（CPU/CUDA 共 90 case），逐项给出 batch / 分辨率 / BN 模式 / optimizer-step / 多步 loss 实测误差：见 [`cv_alignment_matrix.md`](cv_alignment_matrix.md)（**CUDA 48/48 PASS，CPU 48/48 PASS**；CPU 原先唯一失败 `mobilenetv2 bs1_32_train_1step` 已通过按 PyTorch THNN `slow_conv2d`/MKL SGEMM 累加顺序的小样本卷积路径、rows=1/rows>1 的 MKL Linear 归约树/反向累加顺序、BN 8-lane 非 FMA 点积/双精度累加及 GAP 8-lane 归约修复；最终代码单算子 CPU 45/45、CUDA 45/45；同设备 PyTorch 参考；CUDA 全部 22 个 train case 逐元素一致、5-step loss 最差相对偏差 2.951e-09；CPU 单步最差 logits max_abs 5.364e-07、loss 4.768e-07、param_grads rel_L2 4.620e-06、after_params 3.815e-06、buffers 1.192e-07，5-step loss 最差 7.835e-03；未放宽阈值；两个模型 5-step 连续重跑各 12 个输出文件 SHA-256 一致；最终版固定确定性 heuristic 首 plan）
- [x] 独立设计文档 [`cv_design.md`](cv_design.md)：算子与反向、网络 shape、BN/Checkpoint、DDP 和非连续输入策略
- [x] CPU/CUDA 与 RTX 5090 训练性能报告：[`cv_performance.md`](cv_performance.md) 含指定平台最终代码真实 CIFAR-10 20 epoch（ResNet-18 91.06%、MobileNetV2 86.59%）、单卡 compute-only PyTorch 对照、CPU batch sweep、DDP 多全局 batch 强/弱扩展和显存口径说明
- [x] MobileNetV2 DDP bonus（2026-12-19 最终代码含 PackGrads/prefetch/异步指标 + sm<12 HostAllReduce 门控，2×RTX 5090 与 2×RTX 4090 实测）：5090 真实 CIFAR-10 固定全局 batch 强扩展 **ResNet-18 2.14×、MobileNetV2 1.51×**（均达标）；每卡 bs=128 弱扩展 **ResNet-18 1.95×、MobileNetV2 1.96×**；4090 固定全局 batch 强扩展 **ResNet-18 1.77×、MobileNetV2 1.51×**，每卡 bs=128 弱扩展 **ResNet-18 1.94×、MobileNetV2 1.92×**。`test_ddp_mobilenet_sync` 全模型梯度 5090 1.304e-08 / 4090 1.118e-08，`test_ddp_grad_sync` 两平台均 1.490e-08，全部 PASS；两平台运行后 `/dev/shm` 均为 0
- [x] 5090 最终代码实际加载运行并通过全部验证：CPU/CUDA 对齐均 48/48（CUDA 全部 22 个 train case 逐元素一致）、单算子 90/90、ResNet-18 20 epoch 精度 91.06% 且单卡全部 batch 点达到 PyTorch 默认 cuDNN 的 0.71–0.98×（高于 0.60× 参考线）、MobileNetV2 86.59%；DDP 强扩展 ResNet-18 2.14× / MobileNetV2 1.51×、弱扩展 1.95× / 1.96×（4090 强扩展 1.77× / 1.51×、弱扩展 1.94× / 1.92×）
- [x] CUDA kernel 优化加分项部分完成：depthwise 卷积、ReLU/ReLU6 与 MaxPool 专用路径有历史 5090 对照；选定 25 个 Conv / ReLU / ReLU6 / MaxPool 前反向用例中 25/25 快于 PyTorch（最小优势 1.017×，采集于逐元素对齐改造前）。depthwise 三个前反向 case 从 0.2466/0.1452/0.1189 ms 降到 0.0772/0.0491/0.0328 ms；最终对齐版 5090 端到端 compute-only 对照与 3090/4090 算子复核已补充
- [x] CUDA kernel / profiling 加分项：已有 5090 两模型历史算子耗时与 depthwise 前后对照；补充最终对齐版 RTX 3090/4090 算子与端到端 event 计时、plan 策略 A/B 数据、2×4090/2×5090 两个模型级 DDP 测试；RTX 3090 上已通过 `sudo` 运行 Nsight Compute 采集 13 个代表算子的 SM/内存/occupancy/寄存器硬件计数器并定位瓶颈（`example/cifar10/results/rtx3090-ncu-metrics.csv`）；RTX 4090 与指定 RTX 5090 受限容器 root 均缺 `CAP_SYS_ADMIN` 且 `RmProfilingAdminOnly=1`，`ncu` 均返回 `ERR_NVGPUCTRPERM`（5090 记录 `example/cifar10/results/rtx5090-ncu-permission.log`）；最终代码 3 seed 精度方差与 AMP 独占吞吐复测已完成，自写卷积算法候选实验仍待补充

## 八、本机（RTX 3090）性能对齐结果

对标脚本：`bench_bn_vs_torch.py`（真实 PyTorch 2.13）与 `/tmp/opencode/infini_bench_bn.cc`；
算子脚本：`bench_tp_ops_cuda_large.py` 与 `/tmp/opencode/infini_bench_cuda_large.cc`。

| 项目 | 改造前 | 改造后 | PyTorch/TensorPlay 参照 |
|---|---:|---:|---:|
| BN fwd `[128,64,32,32]` | 1.02 ms | 0.149 ms | 0.159 ms |
| BN fwd+bwd `[128,64,32,32]` | 3.92 ms | 1.256 ms | 1.075 ms |
| BN 14 个 case 几何平均 | 4.13× | **0.81×** | 1.00× |
| 通用算子 14 case 几何平均 | 1.71× | **1.106×**（中位数 1.04×） | 1.00× |

### 关键性能发现（硬件无关，必须在最终报告中说明）

1. **分配器是框架级头号瓶颈**：`TensorBuffer` 每次构造/析构都调用 `cudaMallocAsync`/`cudaFreeAsync`，3090 上分配 32MB 约 0.85ms、64MB 约 1.7ms，直接让 Linear 前向慢 3×、BN 大 shape 慢 6×。已在 `tensor.cc` 增加按 device+size 缓存块的 CUDA 块缓存，并用 CUDA event 保证跨流复用安全；CPU 路径不变。
2. **归约在 H=1 时启动百万级 block**：`Sum(0)` 对 `[1,4096,1024]` 会启动 4194304 个 block（每 block 仅 1 元素），耗时 7.5ms；已加纯拷贝 fast path，LayerNorm 反向从 7.3ms 降到 0.43ms。
3. **BN 实现**：NCHW FP32 training 前反向走 cuDNN `BatchNormalizationForwardTrainingEx`/`BackwardEx` 以匹配 PyTorch CUDA；其余 dtype/layout 参考 TensorPlay `p10/src/backend/cuda/norm/BatchNormNativeKernels.cuh` 的 Welford 统计、Float2 反向归约、running-stat fold，按 shape/layout 特化 NCHW（小 S 单 warp、大 S split-K）与 NHWC channels-last。running_var 使用无偏估计 `var*n/(n-1)`，与 PyTorch `max_abs <= 1e-5` 对齐。
4. 残余差距集中在 elementwise 反向的通用 broadcast 路径（Add/Sigmoid 约 1.5–1.6×）与 Linear 反向（1.48×），均有明确的专用 kernel 改造方向。

## 九、Conv2d 实现与对标（本机 RTX 3090）

- 模块/自动微分：`nn::Conv2d` + `autograd::Conv2d`（stride / padding / dilation / groups / bias，weight 为 PyTorch 风格 `[out, in/groups, kh, kw]`）。
- CPU：im2col + Eigen SGEMM，逐 group 计算，显式处理 NCHW `[n,o,spatial]` 与 GEMM `[m,o]` 之间的布局转换。
- CUDA：`groups=1` 走 cuDNN v8 backend graph API（fwd / dgrad / wgrad 各自按几何 shape 缓存 plan，复用 workspace buffer）；`groups=in_channels` 走手写 depthwise fwd/dgrad/wgrad kernel，bias 用独立广播 kernel。算法结构参照 TensorPlay `p10/src/backend/cuda/cudnn/ConvV8Kernels.cu`（Apache-2.0）。
- 非连续输入由上层 `contiguous()` 物化；MVP 仅 NCHW FP32。
- 正确性：CPU + CUDA 各 4 个用例与 PyTorch 硬编码参考值对齐（fwd 2e-4、bwd 2e-4），含 stride、无 bias、depthwise；全量 CTest **336/336** 通过。

对标脚本：`bench_conv_vs_torch.py`（真实 PyTorch 2.13 + cuDNN 9.2）与 `/tmp/opencode/infini_bench_conv.cc`；shape 取自 ResNet-18 / MobileNetV2 CIFAR-10（batch 128）。

| 项目 | 结果 |
|---|---:|
| Conv2d 20 case（fwd + fwd+bwd）几何平均 IT/Torch | **1.048×** |
| 中位数 IT/Torch | 1.097× |
| resnet_stem fwd / fwd+bwd | 0.090 / 1.042 ms（Torch 0.090 / 0.745 ms） |
| resnet_l1a fwd / fwd+bwd | 0.329 / 2.339 ms（Torch 0.337 / 1.913 ms） |
| resnet_l3a fwd+bwd | 0.322 ms（Torch 0.942 ms，0.34×） |

差距最大的几项：depthwise 小 spatial 前向（最高 2.3×）与 1×1 pointwise 前向（最高 2.0×）。这是早期 RTX 3090 开发数据；RTX 5090 上的专用 kernel 优化与对照见下方第十一节，不能将这组旧数据当作指定平台结论。

## 十、MVP 网络与训练链路（本机 RTX 3090）

- 新增算子：`ReLU` / `ReLU6` / `MaxPool2d`（CPU+CUDA 独立 kernel）、`AdaptiveAvgPool2d(1)` 与 `Flatten`（由可微 Tensor 运算组合）；残差用 Tensor `Add`。CPU+CUDA 各 5 个 PyTorch 参考值用例通过。
- 顺带修复 CPU reduction 忽略被归约维 stride 的 bug（此前 `Mean(2)` 在 `[N,C,H,W]` 上归约的是最后一维）；不影响 CUDA。
- 网络：`example/cifar10/models.h/.cc` 定义 CIFAR 版 ResNet-18（3×3 stem，无 maxpool）与 MobileNetV2（17 个 inverted residual block）。
- 数据：`example/cifar10/dataset.h/.cc` 提供 padding-4 随机裁剪 + 翻转 + CIFAR Normalize 的读取器；`prepare_cifar10.py` 负责下载转换；无数据时用合成数据冒烟。
- 训练：`example/cifar10/main.cc`（SGD + CrossEntropy + checkpoint + resume）。实测本机 CUDA：
  - `./cifar10 --model=resnet18 --device=cuda --bs=4 --steps=2` → loss 2.75，最终 acc 0.125，耗时 0.38s，checkpoint 保存成功。
  - `./cifar10 --model=mobilenetv2 --device=cuda --bs=4 --steps=2` → loss 2.35，最终 acc 0.25，耗时 0.33s，checkpoint 保存成功。
  - resume：`--resume=<ckpt>` 正常读取 global_step / rng_state 并继续训练。
- Checkpoint：`TrainerState::rng_state` 新增并写入 `trainer_state.json`，单测断言 `0xDEADBEEFCAFEBABE` 往返一致。
- DDP：新增 2-rank `DistributedDataLoader` 分片覆盖测试；全量 **342/342** CTest 通过。
- 全网络数值对标见 `docs/cv_network_alignment.md`：MobileNetV2 logits 完全一致、输入梯度对齐到 1e-13；ResNet18 在常量权重放大到 ~1e15 的情况下相对误差 0.3%–0.65%。

## 十一、RTX 5090 CUDA kernel 优化加分项进度

- 已完成的专用优化：depthwise 权重梯度按 PyTorch block reduction 顺序以 warp-per-batch 归约；小 spatial 的 3×3/stride-2 depthwise 前向走专用 kernel；对齐且满足 shape 条件的 2×2/stride-2 MaxPool 使用 `float2` 读取；ReLU/ReLU6 与二元 elementwise 使用向量化 CUDA 路径。
- 三个 depthwise 前向+反向 case 的优化前后耗时分别为 **0.2466 → 0.0772 ms**、**0.1452 → 0.0491 ms**、**0.1189 → 0.0328 ms**，约 **3.20× / 2.96× / 3.63×**。其中后测的按算子 PyTorch 对照见 `build/cuda-test/validation/rtx5090/operator-comparison-ms.csv`。
- 优化后的定向套件覆盖 25 个 Conv / ReLU / ReLU6 / MaxPool 前向与前反向 case；结果为 **25/25 快于 PyTorch**。该组数据采集于逐元素对齐改造前（对齐版将 1×1 与普通卷积统一走 cuDNN，并将 depthwise 权重梯度改为 PyTorch 归约顺序），因此只保留为历史记录；最终对齐版 5090 的 57 条算子级 event 记录已重新采集（`example/cifar10/results/rtx5090-final-aligned-operators.csv`），最终与 PyTorch 的性能结论以端到端 compute-only 默认与确定性两口径对照为准（ResNet-18 0.71–0.98× 默认 / 1.04–1.46× 确定性；MobileNetV2 0.67–1.38× 默认 / 1.17–1.93× 确定性）。该历史子集不等价于全框架所有 CUDA 算子都快于 PyTorch。
- 已补充：RTX 5090 两模型、batch 32/128 的历史算子级 CUDA event 采样与耗时归因；最终对齐版在指定 5090 上的 CPU/CUDA 双 48/48 对齐、20 epoch 真实 CIFAR、单卡 compute-only PyTorch 对照、2×5090 DDP 正确性与真实 CIFAR 强弱扩展（ResNet-18 强扩展 2.14× / MobileNetV2 1.51×；弱扩展 1.95× / 1.96×）；最终对齐版在 RTX 3090/4090 上的算子/端到端复核与 2×4090 强弱扩展（标准每卡 bs128 弱扩展 ResNet 1.94× / MobileNet 1.92×；固定全局 batch 强扩展 ResNet 1.77× / MobileNet 1.51×）；plan 策略 A/B 对照（计时 plan 选择因跨负载漂移与 5-step loss 超阈已完全回退，最终固定确定性 heuristic 首 plan，5090 batch=1 Linear bias 统一 cuBLASLt epilogue 修复后 train case 全逐元素一致，详见 [`cv_performance.md`](cv_performance.md)）；RTX 3090 上通过 `sudo` 运行 Nsight Compute 2026.3.1 采集 13 个代表算子的硬件计数器（SM/内存/DRAM/L1/L2/occupancy/寄存器/scheduler/hit rate），定位 ResNet 小空间 3×3 低 occupancy、MobileNet 1×1 pointwise wgrad 4.83% occupancy、depthwise 前向 L1 94.62% 及 BN/ReLU 带宽受限等瓶颈；自写确定性 split-K pointwise wgrad 临时实验虽让 mnet_pw1 前反向快约 9%，但 mnet_pw2 退化且 MobileNet 5-step loss 相对偏差 5.932e-02 超阈，已回退并记录；RTX 4090 受限容器缺 `CAP_SYS_ADMIN` 仍返回 `ERR_NVGPUCTRPERM`。多数据增强 seed（42/123/2024）20 epoch 精度方差与最终代码 AMP 独占吞吐复测已完成（见 `cv_performance.md` 文首）；指定 5090 安装 Nsight Compute 2025.3.1 实测仍因受限容器返回 `ERR_NVGPUCTRPERM`（`example/cifar10/results/rtx5090-ncu-permission.log`）；自写 im2col/Winograd/implicit-GEMM 候选仍为可选未完成项。
