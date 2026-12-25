# 用 InfiniTrain 训练 CIFAR-10 视觉模型

[English README](README.md)

本示例用 C++ 训练、评估和恢复 ResNet-18 与 MobileNetV2。CPU 路径使用 Eigen，CUDA 路径使用 CUDA 和 cuBLAS。训练程序直接读 CIFAR-10 官方二进制数据。PyTorch 负责生成独立对照结果，适合评审逐层核对新后端的实现。

## 在 Linux 上运行 CPU 示例

从仓库根目录运行。需要 GCC 13 或更高版本、CMake 3.28 或更高版本、Ninja 和仓库固定的四个子模块。

```bash
git submodule update --init --recursive
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DBUILD_TEST=ON
cmake --build build/cpu --target cifar10 cifar10_validate -j2
python3 example/cifar10/prepare_data.py --directory data
export DATA="$PWD/data/cifar-10-batches-bin"
export OMP_NUM_THREADS=2
build/cpu/cifar10 --dataset="$DATA" --device=cpu --model=resnet18 --limit_train=4 --limit_test=4 --batch_size=2 --epochs=1 --output=build/resnet-cpu
build/cpu/cifar10 --dataset="$DATA" --device=cpu --model=mobilenet_v2 --limit_train=4 --limit_test=4 --batch_size=2 --epochs=1 --output=build/mobile-cpu
```

已有压缩包时，在数据准备命令后附加 `--archive 文件路径`。程序校验官方 MD5，再逐个提取六个批次文件，合计 50,000 张训练图像和 10,000 张测试图像。上面的短测每个模型训练 4 张、评估 4 张，仅用于检查端到端流程。[官方数据说明](https://www.cs.toronto.edu/~kriz/cifar.html)

## 单卡训练与恢复

RTX 5090 需要支持 `sm_120` 的 CUDA 12.8 及以上版本开发工具链。以下配置同时编译双卡所用的 NCCL 后端，需要可发现的 NCCL 头文件和库。仅使用单卡时可设置 `-DUSE_NCCL=OFF`。

```bash
cmake -S . -B build/gpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON -DUSE_NCCL=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DBUILD_TEST=ON
cmake --build build/gpu --target cifar10 cifar10_validate infini_run -j6
export NVIDIA_TF32_OVERRIDE=0
build/gpu/cifar10 --dataset="$DATA" --device=cuda --model=resnet18 --batch_size=128 --epochs=20 --output=build/resnet-20
build/gpu/cifar10 --dataset="$DATA" --device=cuda --model=mobilenet_v2 --batch_size=128 --epochs=20 --output=build/mobile-20
```

每次运行使用新的输出目录。可通过 `--stop_after_step=3` 在第 3 步保存退出，然后用相同的模型、数据、随机种子、总轮数、学习率、batch 和卡数启动新进程，附加 `--resume=build/首次运行/step-3 --output=build/续训`。程序从下一批继续，恢复参数、BN 状态、动量、调度器、采样位置及中途已累计的训练指标。`--weights=路径/initial.bin` 可让 PyTorch 与原生程序获得同一份初值。

训练按 epoch 洗牌，由种子、epoch 和样本 ID 决定补零裁剪和水平翻转。测试仅做归一化。SGD 初始学习率 0.1、动量 0.9、权重衰减 0.0005，每次更新后按余弦调度学习率。ResNet-18 使用 3×3、步幅 1 的 stem。MobileNetV2 使用宽度 1、24 通道阶段步幅 1、dropout 0。两端共用[模型结构表](models.csv)。

`epochs.jsonl` 每行记录训练和测试损失、准确率（0–1）、真实样本数、训练吞吐和 CUDA 内存池的峰值。评审演示可并排显示命令、这份指标和对应的 `step-*` 目录。第 20 轮达到有增强目标所需的测试准确率分别为 80% 和 70%。

## 逐张量核对、双卡和性能

验证脚本使用 Python 3、NumPy 和 PyTorch。仓库内的[小模型数据及 SHA-256](weights/probes/manifest.json)可直接用于数值重放。整网权重与基准张量在本地按需生成。

```bash
V=example/cifar10/validation
P=example/cifar10/weights/probes
python3 "$V/replay.py" build/cpu/cifar10_validate "$P" build/probe-runs --device cpu
python3 "$V/probes.py" compare "$P" build/probe-runs build/probe-report --device cpu
python3 "$V/reference.py" export --model resnet18 --output build/full-ref --batch-size 2 --device cpu
build/cpu/cifar10_validate resnet18 cpu build/full-ref build/full-native example/cifar10/models.csv
python3 "$V/probes.py" compare build/full-ref build/full-native build/full-report --device cpu --full-model resnet18
python3 "$V/restore.py" build/cpu/cifar10 "$DATA" build/restore-check --device cpu
build/cpu/cifar10_validate depthwise cpu "$P/depthwise" build/bn-native trace_bn
python3 "$V/diagnose_bn.py" "$P/depthwise" build/bn-native build/bn-attribution
```

两个小模型各跑三次更新，并额外在第二次更新后重启进程重放第三步。`errors.csv` 保留每个张量的名称和误差。将整网命令中的模型名替换为 `mobilenet_v2` 即可核对另一整网。需要定位中间激活时，对导出器加 `--layers`，对原生探针加末尾参数 `layers`。恢复脚本在完整模型的普通步、尾批前、轮次边界分别退出重启。

```bash
python3 "$V/distributed.py" run build/gpu/cifar10 build/gpu/infini_run "$DATA" build/ddp-verify
build/gpu/infini_run --nproc_per_node=2 --rdzv_endpoint=127.0.0.1:29571 build/gpu/cifar10 --dataset="$DATA" --device=cuda --epochs=1 --batch_size=128 --seed=42 --sample_log --output=build/ddp-epoch
python3 "$V/distributed.py" audit-epoch build/ddp-epoch --size 50000 --global-batch 128 --seed 42
build/gpu/cifar10 --dataset="$DATA" --device=cuda --model=resnet18 --batch_size=128 --warmup_steps=20 --benchmark_steps=100
python3 "$V/reference.py" benchmark --dataset "$DATA" --model resnet18 --device cuda --batch-size 128 --warmup 20 --steps 100 --output build/torch-bench
```

双卡短测使用 16 张训练图和 4 张测试图。`--audit_resume` 导出每个 rank 的实际状态，用于比较新进程恢复时的参数、BN 缓冲区、动量、下一步学习率和 loss，以及整轮汇总指标。全量审计使用与训练相同的种子，逐个核对样本编号、所属 rank、全局步号和每卡批内位置。多轮日志可用 `--epoch` 选择从 0 计数的轮次。

双卡使用独立工作目录和空闲通信端口。两卡本地做 BN，rank 0 在前向、评估和保存前广播 BN buffers。测试包含两卡同输入、不同输入且冻结 BN，以及两卡恢复。当前要求全局 batch 与所取样本数均可被进程数整除。完整一轮应有 391 次更新、每卡 25,000 张、最后每卡 40 张。基准将输入先放入显存，预热后逐步同步，测量前向、反向和 SGD；比较时两端应使用相同初值、输入、卡型、精度和计时区间。

## 权重导出和回读校验

转换工具接受相同架构的 PyTorch 状态字典（`.pt` 或 `.pth`）、原生
StateDict `.bin` 和 `.safetensors`。读取 PyTorch 状态字典采用
`weights_only`。需要 NumPy，使用 `.safetensors` 时还需要安装同名库。
键名须与目标 CIFAR 模型一致，包括 BN 缓冲区。需要重命名时用
`--key-map` 指定源键名到目标键名的 JSON 映射。

```bash
python3 example/cifar10/validation/export_weights.py source.pt initial.bin --model resnet18
python3 example/cifar10/validation/export_weights.py initial.bin model.safetensors --model resnet18
```

工具会回读输出并逐项检查张量名、类型、形状和哈希。另写一份 JSON，记录源文件与输出的
SHA-256、键名映射与每个张量的元数据。
