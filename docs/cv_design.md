# InfiniTrain CIFAR-10 训练支持：设计说明

本说明对应 `example/cifar10/` 的 CIFAR-10 ResNet-18 与 MobileNetV2 实现。比赛基线使用 FP32；CUDA FP16/BF16 autocast 是可选加分路径。范围按两类网络所需的连续 NCHW 输入定义，不声称实现 PyTorch 全部视觉 API。算子语义和未覆盖项见 [`cv_pytorch_semantics.md`](cv_pytorch_semantics.md)，数值对照表见 [`cv_network_alignment.md`](cv_network_alignment.md)。

## 1. 分层结构

训练样例通过 `nn::Module` 组织网络，模块把张量交给 `autograd::Function` 建立反向图，Function 再经 `Dispatcher` 选择 CPU 或 CUDA kernel。CPU 普通卷积默认在检测到 oneDNN 时走 oneDNN 卷积（`USE_DNNL=ON`），不可用时回退 im2col + Eigen GEMM；训练态 BatchNorm、Linear/CrossEntropy、归约与池化使用与 PyTorch CPU 算术舍入点对齐的 CPU 实现（GAP mean 的 cascade sum 固定按 PyTorch CPU 的 8-lane 顺序实现；对 PyTorch dispatcher 在单样本小形状上使用的 THNN `slow_conv2d` 路径，另有按 MKL SGEMM 归约顺序匹配的前反向实现；Linear 前反向按 rows=1 与 rows>1 的 PyTorch MKL 归约树/累加顺序实现，BN 按 8-lane 非 FMA 点积与跨 N 双精度累加实现）。CUDA 普通卷积（含 1×1）全部走 cuDNN v8 backend graph/plan cache，FP32 严格过滤 TensorCore / down-convert / 非确定性 / 降精度归约 engine，并固定取过滤后 heuristic 排序的首个确定性 plan；不采用计时选择候选，因为候选切换会随 GPU 负载改变归约顺序并使 5-step loss 偏差超过阈值（见 [`cv_performance.md`](cv_performance.md)）。`BatchNorm2d` 的 NCHW FP32 training 前反向走 cuDNN `BatchNormalizationForwardTrainingEx`/`BackwardEx`，其余 layout/dtype 与 eval 走自写/既有 kernel；depthwise 前向与输入梯度使用 InfiniTrain CUDA kernel，权重梯度按 PyTorch block reduction 顺序实现。FP32 Linear bias（包括 batch=1）统一使用 cuBLASLt GEMM+bias epilogue（1 MiB workspace，减少一次输出读写与独立 bias kernel），避免 `beta=1` 预填 bias 路径在 RTX 5090 上的 1 ULP 舍入漂移；无 bias 的 batch=1 FP32 Linear 仍走 `cublasSgemv`。GAP mean、CrossEntropy、Linear bias 梯度与 SGD 更新分别复现 PyTorch CUDA 的归约/舍入顺序。数据加载和 Checkpoint 复用框架已有抽象。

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

单算子与模块前反向测试覆盖 CPU/CUDA（`tests/module/test_vision_kernels.cc` 另含 8 个 CUDA 视觉 kernel 重复性/CPU 一致性用例，并覆盖 batch=1 与 batch=32 的 Linear bias 回归）；全网络共享权重报告（[`cv_network_alignment.md`](cv_network_alignment.md)）覆盖代表性 batch=2、32×32、eval 模式下的 logits、loss、输入梯度和参数梯度；完整 batch 1/2/4/8/16/32/64/128、分辨率 32/64、BN train/eval、optimizer step、running stats、checkpoint reload 与 5-step loss 矩阵（48 组配置 × CPU/CUDA 共 96 case）及 45 组单算子矩阵见 [`cv_alignment_matrix.md`](cv_alignment_matrix.md)。矩阵采用同设备 PyTorch 参考（CPU 对 CPU、CUDA 对 CUDA）：

- **CUDA 48/48 PASS（RTX 5090 最终代码）**：全部 22 个 train case 的 logits/loss/input_grad/param_grads/after_params/buffers 均与 PyTorch CUDA 逐元素一致（max_abs=0），所有 case loss 与 buffers max_abs 均为 0，5-step train loss 最差相对偏差 2.951e-09；26 个 eval case 最差 after_params max_abs 3.295e-06、param_grads rel_L2 6.273e-06，均低于阈值。最终代码在 RTX 3090 复跑同样 48/48 PASS；两个模型 5-step 连续重跑重复性校验见 [`cv_alignment_matrix.md`](cv_alignment_matrix.md)。
- **CPU 48/48 PASS（最终代码，Xeon Platinum 8358P AVX512，oneDNN 3.14.2 Release，64 线程）**：全部 48 个 case 通过。原先唯一的失败 `mobilenetv2 bs1_32_train_1step` 已按 PyTorch dispatcher 行为修复：PyTorch CPU 对 `n=1, groups=1, kernel<=3, input_numel<=20480` 的 11 个小 shape 卷积走静态 MKL SGEMM 的 `slow_conv2d` 路径，而其余形状走 oneDNN；最终代码为该狭窄形状范围实现匹配 PyTorch THNN `slow_conv2d` 前反向算术顺序的路径，并修正 Linear 前反向（rows=1 与 rows>1 的 MKL 归约树/累加顺序）、BN（8-lane 非 FMA 点积与跨 N 双精度累加）和 GAP 8-lane 归约。该 case 现为 logits/loss/buffers 全 0、param_grads rel_L2 2.084e-07、after_params max_abs 3.815e-06。单步最差 logits max_abs 5.364e-07、loss max_abs 4.768e-07、param_grads rel_L2 4.620e-06、after_params max_abs 3.815e-06、buffers max_abs 1.192e-07；5-step 最差 loss 相对偏差 7.835e-03；所有改动均未放宽阈值。完整分布见对齐文档。
- **单算子矩阵**：CPU 45/45 PASS、CUDA 45/45 PASS（90/90），覆盖 Conv/BN/ReLU/ReLU6/MaxPool/GAP/Linear/CrossEntropy/Flatten。

测试数量及结果以本 worktree 最新 CTest 运行记录为准；历史文档中的测试计数不可跨构建直接沿用。

FP16/BF16 四组合成数据冒烟只证明训练路径能前向、反向、更新参数并保存 checkpoint，不代表 CIFAR 精度或吞吐。FP32 最终代码在 RTX 5090 完成 20 epoch 真实 CIFAR 精度验收（ResNet-18 91.06%、MobileNetV2 86.59%），并完成 3 个数据增强 seed（42/123/2024）的 20 epoch 精度方差（ResNet-18 91.09% ± 0.09 pp、MobileNetV2 86.20% ± 0.35 pp）；FP16/BF16 完成早期版本 20 epoch 精度验收，并在最终代码上完成 FP32/FP16/BF16 独占 GPU 吞吐 3 次复测；CPU 端到端两模型 20 epoch 也已完成（ResNet-18 91.32%、MobileNetV2 85.93%）；详细实测、batch 吞吐、PyTorch 对照、DDP 正确性与强/弱扩展见 [`cv_performance.md`](cv_performance.md)。MobileNetV2 DDP 正确性与性能已在 5090/4090 实测；指定 RTX 5090 与 4090 均为受限容器（缺 `CAP_SYS_ADMIN`、`RmProfilingAdminOnly=1`），Nsight Compute 返回 `ERR_NVGPUCTRPERM`，5090 权限尝试记录为 `rtx5090-ncu-permission.log`；自写卷积算法候选对照仍属未完成加分项，不声明完成。
