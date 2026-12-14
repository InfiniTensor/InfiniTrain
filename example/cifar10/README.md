# CIFAR-10 本地数据

使用官方 CIFAR-10 binary 归档，或比赛提供的同格式离线包。确认解压目录包含 `data_batch_1.bin` 到 `data_batch_5.bin` 和 `test_batch.bin`。官方归档解压后目录名为 `cifar-10-batches-bin`。将这个目录传给 `Cifar10Dataset`，例如 `data/cifar-10-batches-bin`。[官方数据页及文件校验值](https://www.cs.toronto.edu/~kriz/cifar.html)

若在 Windows 下载官方归档，将文件放到仓库根目录的 `data/.cache/cifar-10-binary.tar.gz`，然后从 WSL 校验并解压。

```bash
echo 'c32a1d4ab5d03f1284b67883e8d87530  data/.cache/cifar-10-binary.tar.gz' |
  md5sum -c - &&
tar -xzf data/.cache/cifar-10-binary.tar.gz -C data
```

- 每条记录为一字节类别和 3072 字节按 RGB 平面存储的图像。数据集返回 CPU FP32 `[3,32,32]` 图像和 UINT8 `[1]` 标签。
- 像素先缩放到 `[0,1]`。RGB 均值为 `(0.4914, 0.4822, 0.4465)`，标准差为 `(0.2470, 0.2435, 0.2616)`。PyTorch 对照脚本应使用相同常量。
- 默认训练增强为四周补零 4 像素后随机裁剪为 `32×32`，再按 0.5 概率水平翻转。评估只归一化，并保持文件顺序。
- 每轮调用 `SetEpoch(epoch)`。数据集用 seed 和 epoch 生成样本顺序，用 seed、epoch 和原始样本编号生成增强。同一工具链下可以复现，DDP 各 rank 用相同 seed 和 epoch 再分片。用 `SampleIndex` 查询原始样本编号。
- 现有 DataLoader 返回 `[B,3072]` 和 `[B,1]`。进入模型前把图像转为 `[B,3,32,32]`，标签继续使用既有 CrossEntropyLoss 支持的 UINT8 格式。

训练集与测试集不混用，小型测试 fixture 也使用相同的二进制记录格式。

在已启用 `BUILD_TEST=ON` 的 CPU 构建目录中验证小型 fixture 和官方数据：

```bash
cmake --build build-baseline-cpu-gcc13 --target test_cifar10_dataset -j2
CIFAR10_DATASET_DIR="$PWD/data/cifar-10-batches-bin" \
  ctest --test-dir build-baseline-cpu-gcc13 -R 'Cifar10(Dataset|Assets)Test' \
  --output-on-failure
```

## 本机统一性能基线

在 WSL 新建独立参考环境，然后运行前台脚本：

```bash
python3.12 -m venv "$HOME/.venvs/infinilm-torch-cu128"
"$HOME/.venvs/infinilm-torch-cu128/bin/python" -m pip install \
  torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
bash example/cifar10/benchmark_local.sh
```

脚本使用 ResNet-18，测 batch 32/64/128，每组预热 5 步后测 3 组各 20 步。双方加载相同初始状态和同一真实 CIFAR-10 批次，输入常驻 GPU，FP32 NCHW，SGD lr=0.01、momentum=0.9、weight decay=0.0005，TF32 关闭、PyTorch cuDNN benchmark 关闭，线程数为 2。测量含前向、交叉熵、反向及 SGD，每组末尾同步。双方都不在计时区间回读 loss 或梯度。测试复用固定输入，报告中的吞吐代表常驻输入训练计算。

结果在 `build-baseline-cuda-gcc13/resident-benchmark/batch-*/performance.json`，包含实际 PyTorch、Python、CUDA、cuDNN 和 GPU、两端吞吐及中位数比例。修改线程、超参数或预热步数时，应同时修改两端调用。可用 `TORCH_BENCH_PYTHON=/实际/python bash example/cifar10/benchmark_local.sh` 选择已核实支持 SM120 的云端 PyTorch 环境。

CPU 使用同一个导出和对照入口。下面跑 ResNet-18 的固定输入吞吐，两边使用 2 线程。报告需注明实际 CPU 型号和 Eigen 开关。

```bash
build=build-baseline-cpu-gcc13
out="$build/paired-cpu-resnet18-eigen-b32"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 INFINI_TRAIN_CPU_CONV2D_EIGEN=1
"$build/cifar10_resnet18" --model=resnet18 --device=cpu \
  --dataset=data/cifar-10-batches-bin --batch_size=32 --benchmark_dir="$out" \
  --benchmark_warmup=2 --benchmark_steps=3 --benchmark_repeats=3 \
  --lr=0.01 --momentum=0.9 --weight_decay=0.0005
python example/cifar10/benchmark_torch.py "$out" \
  --model=resnet18 --device=cpu --threads=2 --warmup=2 --steps=3 --repeats=3
```

多步数值诊断使用独立输出目录。InfiniTrain 启用 `--benchmark_loss_trace --benchmark_warmup=0 --benchmark_steps=5 --benchmark_repeats=1`，PyTorch 对应使用 `--check-loss --warmup=0 --steps=5 --repeats=1`。报告在 `loss-parity.json`，逐步记录两边的 loss 和相对误差。该检查复用同一批输入，正式吞吐实验关闭 loss 追踪。

官方 PyTorch 2.6 的标准 CUDA wheel 提供到 cu126。镜像标为 2.6/CUDA12.8 时，需实际查询 `torch.__version__`、`torch.version.cuda`、`torch.cuda.get_arch_list()` 和 cuDNN 版本。[官方历史版本](https://pytorch.org/get-started/previous-versions/) · [Blackwell 支持说明](https://pytorch.org/blog/pytorch-2-7/)

### 自写 CUDA 训练吞吐复测

新增 CPU 融合 BN 后，先重新配置现有构建目录以纳入新源文件。以下命令在 WSL 的仓库根目录运行。两个构建目录分别沿用原来的 CPU-only 和 CUDA 缓存。

```bash
export PATH="$HOME/.venvs/infinilm/bin:$PATH"
for d in build-baseline-cpu-gcc13 build-baseline-cuda-gcc13; do
  cmake -S . -B "$d" && cmake --build "$d" -j3 --target cifar10_resnet18 || break
done
bash example/cifar10/benchmark_native.sh combined merged
bash example/cifar10/benchmark_cpu.sh
```

merged 在 combined 上启用 `INFINI_TRAIN_CUDA_MERGE_GEMM=1`。普通 3×3 卷积的 stride、padding 均为 1 且输出空间位置数不超过 256 时，按分块将 batch 展开到空间维，反向复用 dW 打包的 dY。前向临时空间额外需要 chunk × 输出通道 × 空间位置 × 4 字节。独立的 `INFINI_TRAIN_CUDA_DEPTHWISE_REDUCE=1` 适用于 padding 1、stride 1/2、2×2 或 3×3、每个输入通道一个输出的 depthwise 反向。其他形状沿用已有逻辑。

CPU 脚本使用 Eigen 和 `INFINI_TRAIN_CPU_BATCHNORM_FUSED=1`，默认两个线程、预热 1 步、测量 3 组各 1 步，按中位数汇总。可设 `REPEATS=1` 做快速检查。两种吞吐脚本都使用固定驻留样本，不能直接换算为完整 epoch 实测结果。

### 自写路径数值复核

```bash
AUDIT_BATCHES="1 8 128" bash example/cifar10/check_native.sh cpu
AUDIT_BATCHES="1 8 128" bash example/cifar10/check_native.sh cuda
```

分别执行两条命令。脚本对每组导出真实输入和训练状态，使用同设备 PyTorch FP32 对照。batch 大于 1 时另测固定输入 5 步 SGD，初始学习率 0.01，动量 0.9，权重衰减 0.0005。超标时脚本继续跑其余用例，最后返回非零。每个目录内的 parity-report.json 和 loss-parity.json 是验收依据。可用 PyTorch 环境运行 `python example/cifar10/diagnose_masks.py <单步导出目录>`，仅在反向诊断中替换 ReLU 导数，输出独立的 mask-diagnostic.json，禁止作为通过依据。

### 早期消融实验

在仓库根目录使用已配置的 `build-baseline-cuda-gcc13` 和本地 PyTorch 环境。下面两条命令任选一条。脚本默认测试 ResNet-18，batch 64 和 128，结果按时间保存于构建目录的 `native-*` 子目录。可设置 `TORCH_BENCH_PYTHON` 指定 PyTorch 解释器。

```bash
bash example/cifar10/benchmark_native.sh
bash example/cifar10/benchmark_native.sh baseline bn columns combined
```

四组都启用 cuBLAS、直接打包权重梯度输入和通道均值优化，关闭 InfiniTrain 的 cuDNN。bn 开启 `INFINI_TRAIN_CUDA_BATCHNORM_FUSED=1`，用于训练态 FP32 BatchNorm2d。columns 开启 `INFINI_TRAIN_CUDA_CONV2D_COLUMNS3X3=1`，用于普通 3×3、stride 1、padding 1 卷积。combined 同时开启两项。两个新开关默认关闭。单步梯度和参数对齐仍有超差，此脚本仅用于性能实验。

CUDA GEMM 路径采用分块批量前向和输入梯度矩阵乘，1×1/stride1/padding0 跳过 im2col。深度和分组卷积使用直接 kernel。可选 cuDNN 路径接受 CMake 的 `INFINITRAIN_CUDNN_ROOT`，由环境变量 `INFINI_TRAIN_CUDA_CONV2D_CUDNN=1` 和 `INFINI_TRAIN_CUDA_BATCHNORM_CUDNN=1` 启用。RTX 5060 和 5090 的 CUDA 构建设置 `-DCMAKE_CUDA_ARCHITECTURES=120`。

最新权重梯度路径将一个分块内的图片一起打包为矩阵，在一次 GEMM 内归约 batch 与空间维。`INFINI_TRAIN_CUDA_CONV2D_BATCH_WGRAD=0` 可切回逐图累加做对照。kernel 的默认展开工作区预算为 16 MiB，手动基线脚本采用 64 MiB，可通过 `INFINI_TRAIN_CUDA_CONV2D_WORKSPACE_MIB` 指定 1～256 MiB。权重梯度打包另用临时空间，实际总 workspace 超过这个展开预算。工作区增大会影响显存，应同时记录峰值。

BatchNorm2d 的 CUDA 按通道归约支持手动 A/B。若是首次构建含该 kernel 的版本，先用 CMake 3.28 或更新版本重新配置已有 CUDA 构建目录，让 CMake 纳入新增源文件。两个模式均启用卷积权重梯度直写，输出分开保存。

```bash
"$HOME/.venvs/infinilm/bin/cmake" -S . -B build-baseline-cuda-gcc13
for mode in 0 1; do
  BENCHMARK_BATCHES="64 128" \
    BENCHMARK_OUTPUT_DIR="build-baseline-cuda-gcc13/bn-ab/mode-$mode" \
    INFINI_TRAIN_CUDA_CONV2D_DIRECT_WGRAD_PACK=1 \
    INFINI_TRAIN_CUDA_BATCHNORM_CHANNEL_MEAN="$mode" \
    bash example/cifar10/benchmark_local.sh || break
done
```

模式 0 使用三次通用 Mean，模式 1 使用 CUDA 按通道归约。各目录的 `performance.json` 记录双方中位数比例和实际开关。

## 双卡数据分片检查

两个 rank 共用同一个 seed 和 epoch 的样本置乱，分别取偶数和奇数位置。全局 batch 128 时，每 rank 使用普通 DataLoader 取本地 batch 64。每 rank 分到 25,000 张训练图，最后一步各有 40 张。审计模式只读取训练集，写出两个 rank 的 step 和原始样本编号后退出。

```bash
build-baseline-cpu-gcc13/cifar10_resnet18 \
  --dataset=data/cifar-10-batches-bin --batch_size=128 \
  --shard_audit_dir=build-baseline-cpu-gcc13/cifar10-shard-audit
```

训练进程、NCCL 梯度同步和分布式 checkpoint 另行接入。

## ResNet-18 单步训练

模型使用 CIFAR stem（3×3、stride 1、无 stem MaxPool），随后是四个 stage，每个包含两个 BasicBlock。通道依次为 64、128、256、512；后三个 stage 的首块使用 stride 2 和 1×1 投影。分类头是全局平均池化与十分类 Linear。此版本沿用 InfiniTrain Conv2d 和 Linear 的默认初始化，BatchNorm affine 初值为 1 和 0。

从 InfiniTrain 根目录执行。两个构建目录分别需要已有 CPU-only 和 CUDA 配置。示例用同一个 seed、batch size 和线程数，方便比较首个训练步。

```bash
cmake --build build-baseline-cpu-gcc13 --target cifar10_resnet18 -j3
OMP_NUM_THREADS=2 build-baseline-cpu-gcc13/cifar10_resnet18 \
  --dataset=data/cifar-10-batches-bin --device=cpu --batch_size=2 --steps=1

cmake --build build-baseline-cuda-gcc13 --target cifar10_resnet18 -j3
OMP_NUM_THREADS=2 build-baseline-cuda-gcc13/cifar10_resnet18 \
  --dataset=data/cifar-10-batches-bin --device=cuda --batch_size=2 --steps=1
```

设置正数 `--steps` 可限制每个 epoch 的训练批次数，同时输出 logits 形状、交叉熵、stem 和分类头梯度的 L2、分类头最大参数更新量和 step 耗时。

## 单卡多轮训练与评估

同一个目标也支持 `--model=mobilenet_v2`。MobileNetV2 使用宽度 1.0、适合 CIFAR-10 的 stride 1 stem、17 个倒残差块、全局平均池化和十分类头。深度卷积通过 Conv2d 的 groups 参数实现，投影卷积后只有 BatchNorm，没有 ReLU6。

`--steps=0` 跑完整训练集。`--evaluate` 在每轮结束后使用测试集计算样本加权交叉熵和 top-1 准确率，`--eval_steps=0` 表示完整测试集。每次训练开始时切换回 Train 模式。默认启用随机裁剪和翻转，传入 `--noaugment` 可以关闭二者。下面使用赛题建议的 SGD 超参数，cosine 在每步 SGD 后更新学习率。默认短训练仍使用普通 SGD。

```bash
OMP_NUM_THREADS=2 build-baseline-cuda-gcc13/cifar10_resnet18 \
  --model=resnet18 --dataset=data/cifar-10-batches-bin --device=cuda \
  --batch_size=128 --steps=0 --epochs=20 --evaluate \
  --lr=0.1 --momentum=0.9 --weight_decay=0.0005 --cosine \
  --checkpoint=build-baseline-cuda-gcc13/resnet18-train.bin \
  --save_model=build-baseline-cuda-gcc13/resnet18-final.bin
```

将 `--model` 和保存文件名换为 MobileNetV2 可运行同配置的第二个模型。短测可用 `--epochs=2 --batch_size=2 --steps=2 --evaluate --eval_steps=2`。模型文件包含参数和 BatchNorm 运行统计，可以用相同结构重新加载做独立评估。

MobileNetV2 的早期版本有 shortcut 实现错误。使用修正后的模型做精度验收时，从新目录开始训练，并为日志、训练断点和最终模型使用新文件名，以免误加载旧结果。

```bash
(
  set -e
  set -o pipefail
  export OMP_NUM_THREADS=2
  build=build-baseline-cuda-gcc13
  run="$build/cifar10-mobilenet-fixed"
  mkdir -p "$run"
  checkpoint="$run/mobilenet_v2-train.bin"
  resume=()
  if [[ -f "$checkpoint" ]]; then
    resume=(--resume="$checkpoint")
  fi
  "$build/cifar10_resnet18" \
    --model=mobilenet_v2 --dataset=data/cifar-10-batches-bin \
    --device=cuda --batch_size=128 --steps=0 --epochs=20 --augment --evaluate \
    --lr=0.1 --momentum=0.9 --weight_decay=0.0005 --cosine --log_interval=10 \
    --checkpoint="$checkpoint" --save_model="$run/mobilenet_v2-final.bin" \
    "${resume[@]}" 2>&1 | tee -a "$run/mobilenet_v2.log"
)
```

```bash
OMP_NUM_THREADS=2 build-baseline-cuda-gcc13/cifar10_resnet18 \
  --model=resnet18 --dataset=data/cifar-10-batches-bin --device=cuda \
  --epochs=0 --batch_size=128 --evaluate \
  --load_model=build-baseline-cuda-gcc13/resnet18-final.bin
```

`--save_model` 保存用于独立评估的模型状态。要续训，在原训练命令中保留模型、数据、批次和优化配置，加上 `--resume=build-baseline-cuda-gcc13/resnet18-train.bin`。保留 `--checkpoint` 可继续在每个 epoch 后更新同一文件。训练 checkpoint 保存模型、BatchNorm buffers、SGD 动量与下一 epoch，并记录重建数据随机顺序和学习率所需的 seed 与配置。cosine 的步数由已完成 epoch 和每轮步数恢复。

做分段测试时，首段可用 `--epochs=1 --schedule_epochs=2`，续跑用 `--epochs=2`。两段都按总长为两个 epoch 的 cosine 曲线运行。续训以 epoch 边界为单位，能恢复到最近一个写入成功的 epoch。

## 单步 PyTorch 对照

在已有 CPU/CUDA 构建目录中重新构建目标，执行一次训练并设置 `--parity_dir`。导出文件使用 InfiniTrain 的二进制状态字典格式，包含实际增强后的 NCHW 输入、标签、训练前全部状态、logits、loss、参数梯度、训练后状态及 ReLU 的输入。文件放在构建目录内，避免提交多份大权重文件。

```bash
for backend in cpu cuda; do
  build="build-baseline-${backend}-gcc13"
  cmake --build "$build" --target cifar10_resnet18 -j3 || break
  OMP_NUM_THREADS=2 "$build/cifar10_resnet18" \
    --dataset=data/cifar-10-batches-bin --device="$backend" \
    --batch_size=2 --steps=1 --lr=0.01 --parity_dir="$build/resnet18-parity" ||
    break
done
```

在装有 PyTorch 的独立环境里运行以下脚本。默认用 PyTorch CPU FP32 做共同参考，也可指定 `--reference-device cuda`。脚本从导出文件加载输入和初始参数，不重复采样或增强。脚本生成 `parity-report.json`，包含整体 max absolute、mean、P50/P95/P99、relative L2、逐张量结果，以及 ReLU 的梯度掩码差异。任一组超过阈值时退出码为 1，报告仍会保存。

```bash
for backend in cpu cuda; do
  python example/cifar10/torch_parity.py \
    "build-baseline-${backend}-gcc13/resnet18-parity" \
    --infinitrain-device "$backend" --lr 0.01 --threads 2
done
```

MobileNetV2 使用同一流程。导出时加 `--model=mobilenet_v2`，把目录改为 `"$build/mobilenet_v2-parity"`，运行 Python 对照时也传入 `--model=mobilenet_v2`。该对照检查 ReLU6 在 0 和 6 两个边界处的反向梯度掩码。

## PyTorch 权重导出与加载

可使用 `example/cifar10/export_torch_weights.py` 将 PyTorch 的 ResNet-18 或 MobileNetV2 参数（含 BatchNorm `running_mean` / `running_var`）直接导出为 InfiniTrain 原生 `CKPT` v1 二进制格式，默认输出至 `example/cifar10/weights/<model>.bin`（该目录默认忽略大体积权重文件，避免误提交）：

```bash
python example/cifar10/export_torch_weights.py --model=resnet18 --seed=42 --verify
OMP_NUM_THREADS=2 build-baseline-cpu-gcc13/cifar10_resnet18 \
  --model=resnet18 --dataset=data/cifar-10-batches-bin --device=cpu \
  --batch_size=1 --steps=1 --lr=0.01 \
  --load_model=example/cifar10/weights/resnet18.bin \
  --parity_dir=build-baseline-cpu-gcc13/resnet18-from-torch
```

如需转换已保存的 PyTorch `.pt` / `.pth` 权重，传入 `--torch-checkpoint=<path>` 即可。
