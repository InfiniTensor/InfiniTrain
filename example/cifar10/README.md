# InfiniTrain CIFAR-10 视觉模型训练指南（CPU & RTX 5090 CUDA / DDP）

本目录实现了基于 InfiniTrain 原生 C++20/CUDA 的 **CIFAR-10 ResNet-18** 与 **MobileNetV2 (`width_mult=1.0`, CIFAR Stage 2 `s=1`)** 全链路训练，支持 CPU、RTX 5090 (`sm_120`) 单/双卡 DDP、严格 FP32 对齐、全图 CUDA Graph + CPU-GPU 重叠以及 V6 端到端 NHWC BF16/FP16 混合精度训练。

- [RTX 5090 单卡与双卡实测验收](results/rtx5090/README.md)
- [完整技术报告（含架构、推导、误差统计、MFU 与四大加分项）](TECHNICAL_REPORT.md)
- [四页 PDF 报告](../../output/pdf/cifar10-rtx5090-report.pdf)

## 目录结构

- **核心源码**：`main.cc`、`model.{h,cc}`、`dataset.{h,cc}`、`local_group.{h,cc}`、`operator_probe.{h,cc}`
- **启动脚本**：`gpu.sh`（CUDA / NCCL / RTX 5090 统一入口）、`cpu.sh`（CPU-only 统一入口）
- **验证与工具脚本 (`scripts/`)**：
  - `prepare_data.py`：CIFAR-10 数据下载与 MD5 / SHA-256 校验
  - `state_dict.py`、`torch_reference.py`、`export_fixture.py`：PyTorch 参照模型与二进制权重导入/导出
  - `verify_cpu.py`：4,297 项严格 FP32 数值对齐、1/2 卡断点续训与分布式分片/梯度验收
  - `benchmark_cpu.py`：12 组 1-GPU / 2-GPU 吞吐与显存对标 PyTorch / PyTorch DDP
  - `run_pipeline.py`、`plot_training.py`、`capture_timeline.sh`、`nd_timeline.py`、`render_gpu_report.py`
- **紧凑对齐权重 (`weights/`)**：`batch.ckpt`、`resnet18.ckpt`、`mobilenetv2.ckpt` 与逐层 shape 清单 `manifest.json`（合计 52 KB）

## RTX 5090 (`sm_120`) 快速开始

在仓库根目录执行（需 CUDA ≥ 12.8、cuDNN 9、NCCL 2、CMake ≥ 3.28、GCC ≥ 11）：

```bash
# 1. 构建训练程序与全部单元测试（sm_120）
CUDAARCHS=120 ./example/cifar10/gpu.sh build

# 2. 准备并离线校验 CIFAR-10 数据集（支持 --archive 指定离线包）
./example/cifar10/gpu.sh data

# 3. 运行 CUDA CTest 回归与 4,297 项严格 FP32 全量数值对齐 + 双卡分布式校验
./example/cifar10/gpu.sh regression -j2 -E '^ContextParallelCUDA\.'
./example/cifar10/gpu.sh verify --full --output build/validation.json

# 4. 运行 50,000 样本双卡分片审计与 12 组 PyTorch / PyTorch DDP 对标
./example/cifar10/gpu.sh shards --world=2 --batch=128 --indices=build/shards
./example/cifar10/gpu.sh benchmark --batches 32 64 128 256 --pair-batch 128 --warmup 10 --steps 30 --output build/benchmark.json

# 5. 20 轮端到端训练（单卡 / 双卡，支持 --amp=fp32|bf16|fp16 与 --cuda_graph=true）
./example/cifar10/gpu.sh train --model=resnet18 --world=1 --batch=128 --epochs=20 --amp=fp32 --checkpoint=build/resnet18.ckpt
./example/cifar10/gpu.sh train --model=resnet18 --world=2 --batch=128 --epochs=20 --amp=fp32 --checkpoint=build/resnet18_ddp.ckpt
./example/cifar10/gpu.sh train --model=resnet18 --world=1 --batch=128 --epochs=20 --amp=bf16 --checkpoint=build/resnet18_bf16.ckpt
./example/cifar10/gpu.sh train --model=mobilenetv2 --world=2 --batch=128 --epochs=20 --amp=fp32 --checkpoint=build/mobilenetv2_ddp.ckpt

# 6. 重载评估与采集 Perfetto CUPTI 时间线
./example/cifar10/gpu.sh eval --model=resnet18 --resume=build/resnet18_ddp.ckpt
./example/cifar10/gpu.sh capture build/trace_rn_ddp resnet18 2 10 5 128
python3 example/cifar10/scripts/nd_timeline.py build/trace_rn_ddp/cupti.sqlite build/resnet18-ddp.pftrace
```

## CPU-only 构建与验收

```bash
./example/cifar10/cpu.sh build
./example/cifar10/cpu.sh data
./example/cifar10/cpu.sh regression
./example/cifar10/cpu.sh smoke
./example/cifar10/cpu.sh verify --full
./example/cifar10/cpu.sh benchmark
```

## 训练配置与断点恢复

- 默认配方：3×32×32 输入、全局 batch 128、20 epoch、严格 FP32、随机裁剪（padding=4）+ 随机水平翻转 + 通道归一化（`--noaugment` 关闭增强）、SGD（`lr=0.1, momentum=0.9, weight_decay=5e-4`）配按 epoch 余弦退火。
- Checkpoint 单文件原子保存模型参数、全部 BN buffers、按名索引的 SGD 动量、调度器进度、epoch/step 与本轮累计指标；可通过 `--stop_after=N` 与 `--resume=<ckpt>` 精确复现跨 epoch 续训。
