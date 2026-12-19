# InfiniTrain CIFAR-10 训练支持：设计说明

本说明对应 `example/cifar10/` 的 CIFAR-10 ResNet-18 与 MobileNetV2 实现。比赛基线使用 FP32；CUDA FP16/BF16 autocast 是可选加分路径。范围按两类网络所需的连续 NCHW 输入定义，不声称实现 PyTorch 全部视觉 API。算子语义和未覆盖项见 [`cv_pytorch_semantics.md`](cv_pytorch_semantics.md)，数值对照表见 [`cv_network_alignment.md`](cv_network_alignment.md)。

## 1. 分层结构

训练样例通过 `nn::Module` 组织网络，模块把张量交给 `autograd::Function` 建立反向图，Function 再经 `Dispatcher` 选择 CPU 或 CUDA kernel。CPU 普通卷积默认在检测到 oneDNN 时走 oneDNN 卷积（`USE_DNNL=ON`），不可用时回退 im2col + Eigen GEMM；训练态 BatchNorm、Linear/CrossEntropy、归约与池化使用与 PyTorch CPU 算术舍入点对齐的 CPU 实现。CUDA 普通卷积（含 1×1）全部走 cuDNN v8 backend graph/plan，FP32 过滤 TensorCore / down-convert / 非确定性 / 降精度归约 engine，默认取启发式排序首个 plan；对 dense 3×3 卷积按几何形状对过滤后的确定性候选做一次 3 次重复 CUDA event 计时，仅当某候选比 heuristic 首 plan 快至少 5% 时切换（1×1 保持 heuristic 首 plan，避免改变 MobileNetV2 pointwise 的多步归约顺序）；`BatchNorm2d` 的 NCHW FP32 training 前反向走 cuDNN `BatchNormalizationForwardTrainingEx`/`BackwardEx`，其余 layout/dtype 与 eval 走自写/既有 kernel；depthwise 前向与输入梯度使用 InfiniTrain CUDA kernel，权重梯度按 PyTorch block reduction 顺序实现。GAP mean、CrossEntropy、Linear bias 梯度与 SGD 更新分别复现 PyTorch CUDA 的归约/舍入顺序。数据加载和 Checkpoint 复用框架已有抽象。

公共模块只声明模型语义和参数；设备分派、临时缓冲区与 kernel 选择留在后端。非连续张量在框架边界经 `contiguous()` 物化，当前视觉 kernel 按连续 NCHW 地址计算，不实现 stride-aware 的卷积视图。

## 2. 算子与反向

### Conv2d

输入 `X[N,C,H,W]` 与权重 `W[O,C/G,KH,KW]` 做互相关，输出空间维为 `OH=(H+2P-D(KH-1)-1)/S+1`、`OW=(W+2P-D(KW-1)-1)/S+1`。对每组把滑动窗口展成 `Xcol[M,K]`，其中 `M=N·OH·OW`、`K=(C/G)·KH·KW`，再与该组权重矩阵相乘并散射回 NCHW；有 bias 时按输出通道广播。

令 `dY=∂L/∂Y`：输入梯度是 `dY` 与卷积核的转置卷积并对重叠窗口求和；权重梯度是输入窗口与 `dY` 的乘积归约；bias 梯度是 `dY` 对 batch 和空间位置的求和。CUDA 普通卷积将这些计算交给确定性选择的 cuDNN plan；depthwise 使用专用前向、输入梯度与权重梯度 kernel。低精度训练中普通无 bias 卷积使用 FP16/BF16 数据；depthwise 和 bias 路径转 FP32 计算后再转回。

### BatchNorm2d

training 时每通道统计当前 batch 与空间位置，使用 batch mean 和有偏方差归一化输出；running mean 按 `r←(1-m)r+mμ` 更新，running variance 使用无偏方差更新。eval 时使用 running statistics，且不更新。反向令 `x̂=(x-μ)/√(σ²+ε)`、`dŷ=dy·γ`，则 `dβ=Σdy`、`dγ=Σ(dy·x̂)`、`dx=(1/M)·rstd·(M·dŷ-Σdŷ-x̂·Σ(dŷ·x̂))`。running statistics 是 FP32 buffer，不交给 optimizer。`eps` 参数以 double 保存并按默认 `1e-5` 传入，避免 `1e-5f` 的提前舍入。CPU BatchNorm 使用按 PyTorch CPU 8-lane 归约与 FMA 舍入点实现的训练前反向与 eval 路径；CUDA NCHW FP32 training 前反向直接调用 cuDNN `BatchNormalizationForwardTrainingEx`/`BackwardEx`（在 double 参数下按 `eps=1e-5` 计算），其余 dtype 与 layout 使用 NCHW split-K Welford / channels-last 等路径，在 kernel 内以 float 计算并由 double 参数转换进入公式。

AMP 将 BatchNorm 输入和 affine 参数置于 FP32 执行，以 FP32 保存统计量；算子反向把梯度还原到 Autograd 边上原始张量的 dtype。

### 池化、激活与分类头

MaxPool 保存每个输出对应的 argmax 位置，反向把梯度累加到获胜输入。ReLU/ReLU6 分别执行 `max(x,0)` 与 `min(max(x,0),6)`，反向按输入区间屏蔽梯度。AdaptiveAvgPool2d 目前只用于输出 `1×1`，其反向把通道梯度均匀分给该通道所有空间位置。Flatten 保留 batch 维并将其余维展平；残差 Add 的两路梯度均为上游梯度（有广播时对广播维归约）。Linear 复用 GEMM，CrossEntropy 对 logits 做 log-sum-exp 并返回 class-index 均值损失。

## 3. 网络与张量形状

输入均为 `[N,3,32,32]`，输出为 `[N,10]`。

| 网络段 | ResNet-18 | MobileNetV2 |
| --- | --- | --- |
| Stem | `3×3, 3→64, stride 1` → `[N,64,32,32]`；CIFAR 配置不含 maxpool | `3×3, 3→32, stride 1` → `[N,32,32,32]` |
| 主体 | 四个 stage，通道 `64/128/256/512`，每 stage 两个 BasicBlock；stage 2–4 首块 stride 2，末端 `[N,512,4,4]` | torchvision width multiplier 1.0 的 17 个 inverted residual block；expand 1×1、depthwise 3×3、project 1×1；分辨率按 stage stride 依次下降到 2×2；末端 1×1 投影到 1280 通道 |
| 分类 | GAP → `[N,512]` → Linear(10) | ReLU6 → GAP → `[N,1280]` → Linear(10) |

ResNet projection shortcut 在通道数或 stride 改变时使用 `1×1 Conv + BN`。MobileNetV2 仅在 stride=1 且输入输出通道一致时加 residual。初始化使用卷积 Kaiming normal（fan_out）、BN weight=1 / bias=0、分类器权重 `N(0,0.01)`；ResNet 每个 block 的第二个 BN weight 初始化为 0。

## 4. 训练、数据和状态

数据读取器支持转换后的 CIFAR-10 binary。训练图像先 padding 4，再随机裁剪回 32×32、随机水平翻转，并按 CIFAR-10 mean/std 归一化；测试集只归一化。`main.cc` 默认使用 batch=128、SGD(momentum=0.9, weight_decay=5e-4)、初始 lr=0.1 和 cosine scheduler，默认 20 epoch；没有真实数据路径时只生成确定性合成样本用于功能冒烟。

Checkpoint 保存模型 state dict（包括 BN buffers）、optimizer、scheduler、global step、epoch 与数据增强 RNG 状态；`--resume` 恢复训练状态，`--weights` 只加载模型权重，二者互斥。DDP 使用数据分片、梯度同步和 `FinalizeModelGrads`；forward 前可广播 BN buffers，optimizer 更新前完成梯度同步，分布式 checkpoint 按 rank 写分片。

`--amp=fp16` 使用静态 loss scale（`--loss_scale`，默认 128），反向后先完成 DDP 梯度同步，再反缩放并执行 SGD；`--amp=bf16` 不缩放。模型参数与 SGD 状态保持 FP32。AMP 仅针对 CUDA 上的 CIFAR 训练入口，不改变竞赛 FP32 基线。

## 5. 验收与复现边界

单算子与模块前反向测试覆盖 CPU/CUDA；全网络共享权重报告（[`cv_network_alignment.md`](cv_network_alignment.md)）覆盖代表性 batch=2、32×32、eval 模式下的 logits、loss、输入梯度和参数梯度；完整 batch 1/8/128、分辨率 32/64、BN train/eval、optimizer step、running stats、checkpoint reload 与多步 loss 矩阵见 [`cv_alignment_matrix.md`](cv_alignment_matrix.md)。矩阵采用同设备 PyTorch 参考（CPU 对 CPU、CUDA 对 CUDA），14 组配置 × CPU/CUDA 共 **28/28 case 全部通过**：CPU MobileNetV2 train 全链路 bitwise 一致；CUDA MobileNetV2 train 全链路与 ResNet-18 单步 logits/loss/input_grad/buffers 逐元素一致，ResNet-18 dense 3×3 确定性 plan 计时选择引入的残余误差为单步 param_grads max_abs 4.862e-06（rel_L2 3.562e-06）、after_params max_abs 4.843e-08、5-step loss 最大相对偏差 4.988e-03，均低于阈值；eval/reload 残余误差在 1e-8~1e-6 量级。测试数量及结果以本 worktree 最新 CTest 运行记录为准；历史文档中的测试计数不可跨构建直接沿用。

FP16/BF16 四组合成数据冒烟只证明训练路径能前向、反向、更新参数并保存 checkpoint，不代表 CIFAR 精度或吞吐。FP32 与 FP16/BF16 的 ResNet-18 / MobileNetV2 已在 RTX 5090 完成 20 epoch CIFAR 精度验收；CPU 端到端两模型 20 epoch 也已完成（ResNet-18 91.32%、MobileNetV2 85.93%）；详细实测、batch 吞吐、PyTorch 对照与 DDP 强扩展见 [`cv_performance.md`](cv_performance.md)。MobileNetV2 DDP 以及完整 profiler / kernel 算法候选对照仍属加分项缺口，未声明完成。
