# InfiniTrain 小型视觉模型训练支持技术报告

2026 年 12 月 21 日 · 训练系统赛道

两款模型已完成 CIFAR-10 训练。早期版本验证了 20 轮精度、断点续训和 ResNet-18 双卡训练。12 月 19 日对照 CPU 和 CUDA 的计算结果。启用可选后端后，两款模型在 24 组确定性对照中均通过原有误差标准。评审还需确认参考设置，正式状态保留为 PARTIAL。

## 1. 设计边界

实现沿用 InfiniTrain 的 Tensor、Module、Autograd Function、Dispatcher、设备后端和测试目录。视觉计算范围为 FP32，当前卷积接口按连续 NCHW 数据执行，覆盖 stride、padding、bias、groups，其中包含普通卷积、1×1 pointwise 和 depthwise；不覆盖 dilation 非 1 或通用 View/Stride。当前 CIFAR 输入读取器直接构造连续数据，目前只验证连续输入，非连续输入需要先转换为连续布局。

CPU 与 CUDA 提供目标网络所需卷积、BN、ReLU/ReLU6、MaxPool2d 与 AdaptiveAvgPool2d 前后向。Flatten、Add、Linear 和 CrossEntropyLoss 复用框架已有能力。算子及模块测试保留在上游测试结构，CPU-only 用例可运行，CUDA 项按环境跳过。

## 2. 网络及训练配置

ResNet-18 为 CIFAR-10 版本，使用 3×3 stem、四个 stage、每 stage 两个 BasicBlock、下采样 projection shortcut、GAP 和 10 类 Linear。32×32 输入各 stage 输出通道/分辨率依次为 64×32×32、128×16×16、256×8×8、512×4×4。

MobileNetV2 固定 `width_mult=1.0`，采用 Conv-BN-ReLU6 与 InvertedResidual。block 按 Expand 1×1、Depthwise 3×3、Project 1×1 组织，仅 stride=1 且输入输出通道相同时使用残差。两模型使用 CIFAR-10 binary 数据、padding 4 随机裁剪、水平翻转、FP32、batch 128、SGD(momentum=0.9, weight_decay=5e-4)、初始 lr=0.1 和 20 epoch cosine schedule。正式 CUDA 训练每轮训练 50,000 张并评估完整 10,000 张测试集。

## 3. BN、Checkpoint、DDP 与数据布局

BN 训练态使用 batch 统计并更新 running statistics，评估态读取 running buffers。参数和 buffers 分开管理。CIFAR 训练示例的 checkpoint 保存模型、SGD 动量及 epoch/step/batch/seed 元数据；DDP 轮内恢复另存进度、cursor、world size 和调度配置。当前训练输入排列与增强可从 seed、epoch、样本索引确定性重建，没有泛化为任意随机源状态的 Checkpoint 协议。恢复测试检查模型权重、BN buffers、SGD 动量、后续 batch、学习率和 loss。归档的单卡及双卡 10+10 重启对照与连续 20 步结果一致。

ResNet-18 DDP 使用 `infini_run` 两进程启动，两个 rank 按全局 batch 切分样本，每 rank 25,000 张，尾批各 40 张。实测分片无交集且并集覆盖 50,000 张，同输入梯度与单卡逐元素相同。双卡支持范围限于 ResNet-18。

## 4. 数值计算与复现条件

卷积前向按组计算输入与卷积核的乘积之和。反向计算输入梯度时，累加所有覆盖该位置的输出梯度与对应权重的乘积。权重梯度按样本和空间位置累加输入与输出梯度的乘积。每组只访问本组通道。最大池化把梯度传回前向选中的最大值位置，全局平均池化把梯度平均分给各输入位置。

批归一化按通道保存均值和标准差的倒数。偏置梯度为上游梯度之和，缩放参数梯度为上游梯度与标准化输入的内积。训练时，输入梯度要扣除均值与方差随输入变化的影响。评估时使用固定统计量。CPU 计算方差时保留双精度的 epsilon，避免提前舍入影响后续层。

原有直接计算路径仍是默认配置。下列设置仅用于专项对照，训练程序由 InfiniTrain 完成计算。PyTorch 用于生成参考数据和独立比较。

| 设备 | 构建选项 | 运行条件 |
|:---|:---|:---|
| CPU | USE_VISION_CPU_REFERENCE=ON | INFINITRAIN_CPU_ONEDNN=1，OpenMP 与 MKL 各 2 线程，MKL 使用 GNU 线程层 |
| CUDA | USE_VISION_CUDNN=ON | INFINITRAIN_CUDA_DETERMINISTIC=1，CUBLAS_WORKSPACE_CONFIG=:4096:8，NVIDIA_TF32_OVERRIDE=0 |

CPU 为 Xeon Platinum 8358P。独立构建的 oneDNN 3.5.3 负责卷积与布局转换，部分小尺寸单样本卷积和全连接层使用 MKL，交叉熵反向使用 SLEEF。独立卷积测试覆盖普通、步幅 2、1×1、逐通道、四组卷积五类输入，前向、输入梯度和权重梯度共 15 项逐元素一致。

GPU 为 RTX 5090，使用 CUDA 12.8、cuDNN 9.7，编译目标为 sm_120。PyTorch 参考使用 CPU 连续 NCHW 和 GPU channels_last 两种内存布局。两端都固定随机种子 5090，启用确定性算法，关闭自动算法测速与 TF32。每次从相同初始状态出发，实际程序只接收初值、输入、标签与形状，连续完成三次更新。

## 5. 数值结果与训练验证

两款模型、两种设备、三种批量（1、8、128）和两种输入尺寸（32×32、64×64）共 24 组。每组检查训练和评估输出、损失、参数梯度、参数更新、动量、输入梯度及批归一化状态。

| 指标 | CPU 实测最大值 | CPU 上限 | CUDA 实测最大值 | CUDA 上限 |
|:---|---:|---:|---:|---:|
| 分类分数绝对误差 | 0 | 1e-4 | 2.8610e-6 | 1e-3 |
| 分类分数相对 L2 | 0 | 无单独要求 | 1.4763e-6 | 1e-4 |
| 损失绝对误差 | 9.5367e-7 | 1e-5 | 9.5367e-7 | 1e-5 |
| 参数梯度相对 L2 | 0 | 1e-4 | 0 | 1e-3 |
| 更新后参数绝对误差 | 0 | 1e-5 | 0 | 1e-5 |
| 批归一化统计量绝对误差 | 0 | 1e-5 | 0 | 1e-5 |

相对 L2 为误差向量的二范数除以参考向量二范数加 1e-12 后的值。每步损失相对偏差均在 1% 以内，变化方向一致。CPU 两次运行的 17,220 个输出文件逐一相同。CUDA 的 17,220 个输出与此前两次运行一致。与各自的参考相比，CPU 有 28 个损失文件存在微差，CUDA 有 50 个损失或评估分类分数文件存在微差。

在旧参考下，GPU 批量 8、32×32 的两组测试仍超差。ResNet-18 三步超差的参数梯度数依次为 0、17、61，MobileNetV2 为 0、154、158。PyTorch 默认设置重新导出也会偏离旧参考。浮点求和顺序会改变接近零的激活值，进而改变反向传播。固定算法后，两次导出结果相同。详见[逐组结果](matrix.csv)和[非零误差分布](differences.csv)。

| 验证项目 | 测试范围 | 结果 |
|:---|:---|:---|
| ResNet-18 | 单卡第 20 轮，重新加载后评估 | 9,201 / 10,000，准确率 92.01% |
| MobileNetV2 | 单卡第 20 轮，重新加载后评估 | 9,139 / 10,000，准确率 91.39% |
| CPU 训练 | 每个模型训练 44 步，再加载模型 | 两款模型均完成全测试集评估 |
| ResNet-18 双卡 | 391 步，合计 50,000 张 | 无重复样本，同输入 62 组参数梯度最大误差为 0 |
| 12 月 19 日 CPU 自动测试 | 默认构建、完整构建开关关闭及开启 | 每种配置 304 项通过，19 项跳过，0 项失败 |

训练精度和双卡数据来自此前的完整训练。逐轮数据见 [ResNet-18](resnet18.csv) 和 [MobileNetV2](mobilenet_v2.csv)。

![训练过程](epochs.png)

## 6. 早期版本性能

GPU 性能在 RTX 5090、CUDA 12.8.61、FP32 下进行。每项正式对比采用 20 步预热、100 步采样、5 次重复，吞吐、step 中位数/P95 取重复统计。ResNet-18 global batch 128 下 InfiniTrain direct 单卡为 285.29 张/秒，step 中位数/P95 为 448.49/449.75 ms；PyTorch 为 5,928.78 张/秒和 21.42/22.62 ms，显存采样峰值分别 1,672/1,942 MiB。InfiniTrain 单卡为 PyTorch 的 4.81%，低于自写 kernel 25% 参考值。双卡 551.18 张/秒，加速比 1.932×，达到参考值。

ResNet-18 的 batch 32、64、256 direct 吞吐分别为 265.50、279.23、282.62 张/秒，相对 PyTorch 为 6.62%、5.34%、4.53%。MobileNetV2 batch 128 为 458.59 张/秒，对照 PyTorch 7,480.01 张/秒，为 6.13%。默认 direct 与 opt-in 候选分开报告。

3×3 输入梯度候选五对吞吐均值汇总为 608.82 张/秒，direct 为 285.35 张/秒，提升 2.13×，候选为 PyTorch 的 10.27%。候选仅通过定向测试及两种 shape 三步逐字节对照，完整 CTest 结果使用默认 direct 路径。Nsight Systems 25 步采样中输入梯度占 GPU kernel 时间 62.9%；Nsight Compute 硬件计数器因权限不足未采集。CPU 重复期间部分主机资源与其他作业重叠，CPU 性能仅作带限制的实测记录。

上述数据只代表早期配置，新版可选后端需要单独测量。

## 7. 下一阶段

1. 在相同硬件上对比默认实现、卷积优化版、cuDNN 和 PyTorch。测量每批 32、64、128、256 张时的吞吐、耗时和显存，按实测耗时选择优先优化的算子。
2. 用同一版源码复测保存与恢复、双卡同步、GPT-2、LLaMA3 及 MNIST。核对批量或显卡数量变化时的恢复行为。
3. 请评审确认确定性参考的适用范围。另行评估 MobileNetV2 双卡和混合精度训练。

## 8. 12 月 21 日无卡构建与复测

使用 Xeon Platinum 8358P、CMake 3.31.4、Python 3.12、PyTorch 2.6.0a0、torchvision 0.20.0a0 和 NumPy 1.26.4。默认 CPU 构建和完整 CPU 构建（分别关闭、启用可选后端）每种配置各执行 326 项，308 项通过、18 项跳过、0 项失败。已设置真实数据及参考文件，图像增强用例通过。clang-format 16、Black 24.10、clang-tidy 18 和 IWYU 在本地 Linux 环境通过。CUDA 两款训练程序均含 sm_120，关闭 NCCL。本次没有 GPU，CUDA 运行、双卡和训练精度仍引用此前记录。

可选 CPU 后端的 12 组三步测试全部通过。17,220 个输出文件的 SHA256 均与 12 月 19 日的实际输出一致。与确定性 PyTorch 参考相比，28 个损失文件有差异，最大绝对误差为 9.537e-7。另从头生成 ResNet-18 批量 8、32×32 的参考，三步对照通过。

两款模型各训练 3 步，每批 128 张。保存模型后启动独立进程，重新评估全部 10,000 张测试图。下表只验证模型重载，不代表收敛精度或恢复优化器后的续训效果。

| 模型 | 保存前命中 | 重载后命中 | 保存前损失 | 重载后损失 |
|---|---:|---:|---:|---:|
| ResNet-18 | 1,171 | 1,171 | 2.812209603 | 2.812209603 |
| MobileNetV2 | 1,000 | 1,000 | 2.318096133 | 2.318096133 |

[CPU 逐组明细](cpu-recheck.csv) · [12 月 21 日 CPU 日志节选](cpu-log.png) · [12 月 19 日 CUDA 日志节选](cuda-log.png)

### 构建与测试

在仓库根目录使用 Bash、CMake 3.28 以上、Ninja 和支持 C++20 的编译器。将 CIFAR10_ROOT 设为解压后的 CIFAR-10 binary 目录，内含 5 个 data_batch 文件和 test_batch.bin。测试参考由 PyTorch 生成，训练程序不链接 libtorch。

```bash
set -euo pipefail
git submodule update --init --recursive
export CIFAR10_ROOT="${CIFAR10_ROOT:?请设置 CIFAR-10 数据目录}"
export CIFAR10_ORACLE="$(mktemp)"
PYTHONPATH=example/cifar10 python3 - <<'PY'
import os
from pathlib import Path
from generate_p0_fixtures import cifar_fixture
cifar_fixture(Path(os.environ["CIFAR10_ROOT"]), Path(os.environ["CIFAR10_ORACLE"]))
PY
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DBUILD_TEST=ON
cmake --build build/cpu -j8
OMP_NUM_THREADS=2 ctest --test-dir build/cpu -j4 --output-on-failure
```

### 可选 CPU 后端与三步比较

需要 AVX2、FMA、oneDNN 3.5.3（OpenMP）、SLEEF 3.6.0 和 MKL 2021.1.1。将 PREFIX 设为安装 oneDNN、SLEEF 的前缀目录，MKL_INCLUDE_DIR 指向包含 mkl_cblas.h 的目录，MKL_RT_LIBRARY 指向 libmkl_rt.so。保证运行时能找到相应共享库。以下示例仅把初始模型和样本交给 InfiniTrain。

```bash
export BIN="$PWD/build/reference"
cmake -S . -B "$BIN" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DBUILD_TEST=ON -DUSE_VISION_CPU_REFERENCE=ON \
  -DCMAKE_PREFIX_PATH="$PREFIX" -DMKL_INCLUDE_DIR="$MKL_INCLUDE_DIR" \
  -DMKL_RT_LIBRARY="$MKL_RT_LIBRARY"
cmake --build "$BIN" -j8
set -euo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export MKL_THREADING_LAYER=GNU INFINITRAIN_CPU_ONEDNN=1
export PYTHONPATH="$PWD/example/cifar10"
work=$(mktemp -d)
model=resnet18
mkdir "$work/input" "$work/actual"
python3 - "$work/reference" "$CIFAR10_ROOT" "$model" <<'PY'
import sys
from pathlib import Path
import torch
from resnet_oracle import export
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
out = Path(sys.argv[1])
out.mkdir()
export(Path(sys.argv[2]), out, 8, name=sys.argv[3], fixture=True, side=32, steps=3)
PY
cp "$work/reference/"{init.*,input.*,input-shape.txt} "$work/input/"
"$BIN/cifar_$model" cpu align-fixture "$CIFAR10_ROOT" "$work/input" "$work/actual" 8 3
python3 example/cifar10/resnet_oracle.py cpu "$work/reference" "$work/actual" --model "$model" > "$work/results.jsonl"
tail -1 "$work/results.jsonl"
```

替换 model 为 mobilenet_v2 可测试另一款模型。更改批量时同时调整 export 的第三个参数和 align-fixture 的倒数第二个参数。输入边长由 side 指定。每组使用新的 work 目录。

### 短训和独立复评

沿用上节 shell 变量，检查 SHORT 和 EVAL_CHECKPOINT 两行中的命中数、总数和测试损失。

```bash
"$BIN/cifar_$model" cpu train-short "$CIFAR10_ROOT" "$work/input" "$work/train" 128 3
"$BIN/cifar_$model" cpu eval-checkpoint "$CIFAR10_ROOT" "$work/train/short-checkpoint/model.bin" 128
```

### CUDA 构建

需要 CUDA 12.8 以上和 cuDNN 9.7 的开发文件。将 CUDNN_FRONTEND_INCLUDE_DIR 设为含 cudnn_frontend.h 的目录。

```bash
cmake -S . -B build/cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TEST=ON \
  -DUSE_CUDA=ON -DUSE_NCCL=OFF -DUSE_VISION_CUDNN=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DCUDNN_FRONTEND_INCLUDE_DIR="$CUDNN_FRONTEND_INCLUDE_DIR"
cmake --build build/cuda -j8 --target cifar_resnet18 cifar_mobilenet_v2
```

## 9. 12 月 21 日有卡 CUDA 复测

复测使用个人 Fork 提交 `51f8f50525e02e812d439cff95bbc8b82f967ca7` 对应源码。设备为 RTX 5090，驱动 610.43.02、CUDA 12.8.61、cuDNN 9.7。开启 CUDA、测试和可选 cuDNN，关闭 NCCL，编译 `sm_120`。完成完整构建后 CTest 316 项通过、20 项跳过、0 项失败，10 项 CUDA 测试全部通过。

两款模型分别完成 3 步 CUDA 短训、checkpoint 独立重载和完整测试集评估。ResNet-18 训练内和重载评估都命中 999/10,000。MobileNetV2 都命中 1,000/10,000。短训结果用于验证运行链路，不代表 20 轮精度。

CUDA 三步对齐覆盖两款模型、batch 1/8/128、32×32/64×64，共 12 格。与确定性 PyTorch CUDA 参考比较，12 格全部通过，17,220 个张量检查无失败。Logits 最大绝对误差为 `2.861e-6`，relative L2 最大值为 `1.477e-6`。参数梯度 3,960 项、模型与 BN 状态 7,848 项逐元素一致。Loss 最大绝对误差 `9.537e-7`，多步 loss 相对误差最大值 `1.898e-7`。

严格对齐官方状态仍为 `PARTIAL`。这组 CUDA 结果使用确定性 PyTorch 参考，历史参考下出现的差异仍待评审确认。完整分项见 [CUDA 复测结果](cuda-20261221/README.md)、[逐组误差表](cuda-20261221/summary.csv) 和 [12 格张量对照](cuda-20261221/matrix/)。

![12 月 21 日 CUDA 测试结果](cuda-log-20261221.png)
