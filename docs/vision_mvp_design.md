# 小型视觉模型训练 MVP 设计

状态为待人工设计审查。接口以 InfiniTrain 的 `nn::Module`/`Forward` 及 PyTorch 的参数语义为基础；当前已完成的实现切片单独列出。

## Conv2d CPU 参考切片

当前实现位于 `infini_train/include/nn/modules/conv.h`、`infini_train/src/autograd/conv.cc` 和 `infini_train/src/kernels/cpu/conv.cc`（相对上游仓库根）。Module 注册 `weight` 和可选 `bias`，按每组 fan-in 初始化。首版只接收正尺寸连续 NCHW FP32，Module 使用标量 kernel、stride 和 padding，dilation 固定 1。不引入新的 View/Stride 语义。

Autograd 在设备分发前校验类型、设备、布局和形状，并统一计算输出几何。CPU 直接遍历有效采样点，无 im2col、BLAS 或 PyTorch 运行时依赖。正反向共用窗口映射，按输出通道所属组选择输入通道；反向重叠窗口累加，按需保存输入/权重，bias-only 路径只归约上游梯度。CUDA 参考实现复用相同几何和梯度槽，按元素分别计算输出、输入梯度与权重梯度，不用原子累加、cuDNN 或 CPU 回退；待 CUDA 编译与执行验证。

## BN、池化与 ResNet-18 CPU 切片

- `BatchNorm2d` 当前仅支持连续 NCHW FP32。训练在每通道有效值少于两个时于分发前拒绝输入；CPU 用双精度累加统计量，归一化用有偏方差，更新运行方差用无偏估计。仿射参数与持久 buffer 独立；计数为标量 INT64，dtype 转换只接受 FP32，不转换计数。反向保存本次模式、必要的归一化值和逆标准差，不依赖下一次前向更新后的 buffer。
- `MaxPool2d` 当前只支持连续 NCHW FP32 和标量窗口；stride=0 表示默认步长（窗口大小）。CPU 只比较有效坐标，有限值并列保留首个，遇到 NaN 选择最后一个 NaN。反向按前向索引合并重叠梯度；不需要梯度时不分配索引。
- `example/cifar10/resnet.cc` 实现 CIFAR stem、四阶段各两块、步长为 2 时的投影捷径、全局均值池化和 10 类 head。GoogleTest 固定输入上验证单步 SGD；CPU 训练 CLI 另见下节。
- BN 和 MaxPool 已加入 CUDA 参考 kernel。BN 每通道使用同一线程计算归约，MaxPool 反向对选中位置做原子累加；不使用 CPU 回退。CUDA 待编译与执行验证，固定测试算例不是 PyTorch 数值对齐。

## 接口与算子

所有图像输入采用连续 FP32 NCHW，卷积权重采用 OIHW，分组权重形状为 `[Cout, Cin/groups, Kh, Kw]`。二维参数支持同值标量和高宽二元组，用单一内部表示。校验维度、设备、类型和输出尺寸后再分配输出或更新状态。输入布局在框架入口统一处理。当前 Tensor 只表示连续布局，fixture 需显式写入连续存储。

| 拟议接口 | 前向 | 反向及保存内容 |
| --- | --- | --- |
| `Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, groups=1, bias=true)` | 分组互相关，边界补零，dilation 固定为 1。输出空间每轴为 `floor((input + 2*padding - kernel)/stride)+1`。校验通道可被组数整除、核大小和步长为正、padding 非负。bias 加到各输出通道。 | `dX` 将输出梯度乘权重累加到有效输入位置，`dW` 将对应输入与输出梯度的积沿 batch 和空间求和，`db` 沿相同维度归约。依据 `needs_input_grad()` 为 `dX` 存权重、为 `dW` 存输入，保存原形状与卷积参数。 |
| `BatchNorm2d(num_features, eps=1e-5, momentum=0.1, affine=true)` | 训练按 N/H/W 每通道计算均值和有偏方差，输出 `gamma*xhat+beta`。更新运行方差时乘 `m/(m-1)`，其中 `m=N*H*W`。训练在 `m<=1` 时在修改 buffer 前报错。评估使用运行统计。`affine=false` 以 1 和 0 代替 gamma 和 beta。 | 训练时 `dX = gamma*inv_std*(g - mean(g) - xhat*mean(g*xhat))`，评估时 `dX = g*gamma*inv_std`。`dgamma=sum(g*xhat)`，`dbeta=sum(g)`。保存本次前向模式、所需的 `xhat`、`inv_std` 和 gamma，统计量来自该次前向。 |
| `ReLU()`、`ReLU6()` | 分别截断到 `[0,+∞)` 和 `[0,6]`，采用非原地实现。 | 由输入或输出计算掩码，仅在 `x>0` 或 `0<x<6` 处透传梯度。端点梯度为零。以 fixture 验证非有限输入行为。 |
| `MaxPool2d(kernel_size, stride=kernel_size, padding=0)` | 窗口只比较有效元素，padding 对应负无穷语义。保存每个输出的输入平面索引。有限值相同的窗口按遍历顺序选第一个最大值。 | 按索引累加输出梯度。重叠窗口对同一输入的梯度求和。用固定 fixture 验证并列、padding 和非有限输入。 |
| `AdaptiveAvgPool2d(output_size=1)` | 对每个 N/C 平面求 H/W 均值，输出 `[N,C,1,1]`。其他输出尺寸在 MVP 入口校验。 | 将每个输出梯度除以 `H*W`，分配到本平面每个输入位置。上下文保存输入形状。 |
| `Flatten(start_dim=1, end_dim=-1)` | Module 包装现有 Tensor 展平入口，检查负轴归一化和合法轴范围。 | 将输出梯度恢复为原形状，验证 batch 维保持及非默认轴。 |
| 残差 `Tensor::Add(other)` | 复用现有 Add，两个分支对同形状 NCHW 张量逐元素相加。 | 两条分支各接收上游梯度。共享前驱或两输入指向同一张量时验证贡献累加。 |

## CPU、CUDA 与 Autograd

`nn` 层注册权重、buffer 和子模块，走 `Module::operator()` 和已有 hook。Autograd Function 负责输入槽、输出槽及反向所需上下文，按设备经 Dispatcher 到 kernel。可选 bias 和 affine 参数保持与 Function 输入位置一致，关闭梯度时省略反向数据。设备层只接收已校验的数据与配置。参考实现里的 PyTorch 用于离线 fixture 和对照训练。

CPU 首先实现直接循环与通道归约，可在输出元素、输入梯度元素或独立通道上并行，避免跨线程写入冲突。CUDA 第一版选可读的输出收集和分块归约。卷积 `dX` 以输入为单位收集，检查输出坐标是否与 stride 对齐。`dW` 和 BN 归约分块，MaxPool 反向可先按输入收集同一窗口贡献。沿框架 stream 分配和运行，避免额外设备同步。优化路径按实测决定，可选分组 GEMM 或 cuDNN，报告实际调用、库版本、工作区、精度和计时方式。已有 Linear 与 CrossEntropyLoss 继续承担分类头和损失。

## 训练模式、BN 和 Checkpoint

`Module::Train(bool mode=true)`、`Eval()`、`IsTraining() const` 延续现有 C++ 命名，构造默认训练态，沿已注册子模块递归传播。包含共享子模块、嵌套容器和 DDP 包装的模式测试。评估入口独立设置 no-grad。对当前默认行为做 GPT-2、LLaMA3 与 MNIST 回归。

BN affine 的 `weight`、`bias` 是参数。`running_mean`、`running_var` 和整型 `num_batches_tracked` 是持久 buffer，初值分别为 0、1、0。有效训练 forward 每次计数加一，统计量按 `(1-momentum)*running + momentum*batch` 更新。eval 和 backward 只读状态。迁移设备后按当前注册项取得 buffer，避免持有迁移前指针。上游 `Module::To(DataType)` 当前会转换所有 buffer，BN 要保留计数器的整型 dtype，优先设计局部处理并验证设备与 dtype 转换、状态字典键值和加载后的下一次更新。[上游 Module 实现](https://github.com/InfiniTensor/InfiniTrain/blob/master/infini_train/src/nn/modules/module.cc)

先复用现有模型、优化器和 Trainer checkpoint 政策，CIFAR MVP 在 epoch 边界保存。记录模型参数与 BN buffer、优化器状态、学习率调度进度、下一 epoch、全局 step、shuffle/增强种子与数据进度。恢复时先建同结构模型并迁移设备，再按现有加载约定加载权重和优化器，进入训练前重建数据顺序并显式切 train 模式。DDP 采用本地 BN 时，精确续训要保留各 rank 的统计量或执行与连续训练一致的同步策略。重启对照比较下一批样本 ID、输出、loss、梯度、参数和 BN buffer。固定种子测试继续跑到下一次保存，并做 eval 输出对照。

## CIFAR-10 与双卡

入口 `cifar10` 按二进制格式读取五个训练批文件和一个测试批文件，保持 CHW 平面顺序，用 255 缩放像素。DataLoader 堆叠后恢复 NCHW；训练每 epoch 按 seed+epoch 洗牌，并保留末批。评估用 `Eval()` 和 no-grad，按样本数汇总交叉熵和准确率。本切片不加入数据增强或学习率调度。单卡 CUDA 使用 `--device cuda`，仅输入、标签和统计读回跨设备；该路径未实测。

`--model mobilenetv2` 选择 width_mult=1.0 的 CIFAR MobileNetV2：stride-1 stem，倒残差使用 1×1 展开、3×3 depthwise 和线性 1×1 投影，只有同形状 stride-1 块添加跳连。两种模型都复用已有 Adam 和磁盘 Checkpoint。训练入口仅允许 epoch 边界恢复；从累计样本数推导下一 epoch、用全局步数校验批数。恢复时应保持同一模型、数据、batch size、seed 与学习率；现有训练状态没有持久化全部输入配置，CLI 无法验证这些选项全部相同。双卡和实测对齐仍未交付。

CIFAR ResNet-18 采用 `3x3/stride 1` stem，移除 ImageNet stem 池化，四阶段各两块，通道为 64/128/256/512。换尺度块用投影捷径，最后 adaptive avg pool、flatten 和 10 类 Linear。MobileNetV2 固定 `width_mult=1.0`，以 ReLU6、`groups=expanded_channels` 的 depthwise、`groups=1` 的 1x1 pointwise 和条件捷径验证分组实现。CIFAR stem、stage stride、归一化、增强、初始化、优化器和调度配置需与 PyTorch 参考及运行日志一起固定。

首个训练 smoke 用有限样本验证样本到 logits、loss、反向和参数更新。DDP 使用全局统一的随机排列，并以全局 batch 切出各 rank 子批。首个覆盖测试可选全局 batch 100、每卡 50，50,000 个样本恰好 500 步。一般 batch 配置要显式处理尾批，采样测试按 ID 验证两卡交集为空、并集覆盖全部。每步验证两卡梯度以及相同分片、相同 loss 归约的参考梯度，记录最大误差、均值、分位数与样本数。

独立卡上的 BN 采用各自的批统计，参考梯度须按同样分片做本地 BN 后聚合。若赛题正式定义以单卡全局批训练态 BN 为基准，需要在设计审查时确认并纳入同步 BN，前向跨卡归约计数、均值和方差所需统计，反向归约 `g` 和 `g*xhat` 的通道统计。评估使用显式、可重复的 buffer 策略，并在 Checkpoint 中记录。

## 里程碑和验收证据

1. 锁定上游 SHA 和子模块版本，完成 CPU 基线并经人工审查。实现 CPU 视觉算子、递归模式与 BN 状态测试，完成 ResNet-18 smoke，组成中期 PR。新用例沿上游测试注册，至少覆盖分组/深度卷积、无 bias、stride/padding、BN train/eval、池化重叠和非光滑边界、残差共享前驱。有限差分选在可微点，边界使用固定预期。
2. 对齐 CUDA kernel，增加 MobileNetV2、CIFAR 完整训练、Checkpoint 恢复及双卡 DDP。CPU-only 构建不注册 CUDA 用例，CUDA 构建缺少可用设备时使用上游的跳过机制。CPU/CUDA 均用相同版本 PyTorch 生成固定 fixture，记录 forward、梯度、running stats、步进后参数的最大/平均误差与分位数。正式阈值表待取得，按表判定。
3. 用双 RTX 5090、CUDA Toolkit ≥12.8 采集单卡和双卡数据。20 epoch 测试精度目标为 ResNet-18 ≥80%（无增强 ≥75%）、MobileNetV2 ≥70%（无增强 ≥65%）。DDP 梯度最大误差 ≤1e-5，分片不重叠并覆盖全量，加速比 ≥1.5。ResNet-18 单卡 CUDA 吞吐相对 PyTorch 的目标为 cuDNN ≥60%、自写 kernel ≥25%。记录 warmup、同步计时、batch、精度、线程、输入预处理及参考配置，每项附可复现执行命令、原始结果和误差统计。实验脚本及实测产物放 `experiments/`，报告放 `docs/`，小型对齐权重放约定的 `example/cifar10/weights/`。
4. 按上游质量流程检查最终工作树，复跑 GPT-2、LLaMA3、MNIST 回归，完成设计、对齐分析、测试及性能报告，准备可 review 的上游 PR。[上游贡献规范](https://github.com/InfiniTensor/InfiniTrain/blob/master/AGENTS.md)
