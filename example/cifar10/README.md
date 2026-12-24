# CIFAR-10 & ImageNet Vision Training Examples (ResNet-18 & MobileNetV2)

This directory provides end-to-end training, evaluation, Bit-Exact checkpoint resume (including CUDA Graph mode), multi-GPU NCCL DDP, and strict FP32 PyTorch numerical alignment tools for **ResNet-18** and **MobileNetV2** in InfiniTrain.

All vision operators (`Conv2d`, `BatchNorm2d`, `MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d`, `ReLU`, `ReLU6`, `Dropout`, cross-layer fusions `FusedBatchNorm2dActDepthwiseConv3x3BatchNorm2d` and `FusedBatchNorm2dReLUConv3x3`, plus `SGD` with momentum/weight-decay/BF16 shadow weights) are implemented in **pure self-written CUDA/PTX + cuBLASLt (zero cuDNN dependency)** with full CPU OpenMP parity and **100% preserved `StateDict()` keys**.

## 1. Dataset Preparation

Download and extract the official CIFAR-10 binary dataset (`cifar-10-binary.tar.gz`, MD5 `c32a1d4ab5d03f1284b67883e8d87530`) so that `<CIFAR10_DIR>` contains:

```text
<CIFAR10_DIR>/
├── data_batch_1.bin
├── data_batch_2.bin
├── data_batch_3.bin
├── data_batch_4.bin
├── data_batch_5.bin
└── test_batch.bin
```

## 2. Build Instructions

### RTX 5090 (CUDA 12.8+, `sm_89` / Native Blackwell `sm_120`, Single-GPU & DDP)

```bash
# Single-GPU / Multi-GPU DDP (native Blackwell sm_120 recommended on RTX 5090)
cmake -S . -B build-cuda -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=ON \
  -DUSE_NCCL=ON \
  -DBUILD_TEST=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build-cuda -j

# Full CUDA + NCCL CTest suite (366/366 PASS)
OMP_NUM_THREADS=4 ctest --test-dir build-cuda --output-on-failure --timeout 300
```

### CPU-Only Build & Regression Tests

```bash
cmake -S . -B build-cpu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=OFF \
  -DUSE_NCCL=OFF \
  -DUSE_OMP=ON \
  -DBUILD_TEST=ON
cmake --build build-cpu -j
OMP_NUM_THREADS=4 ctest --test-dir build-cpu --output-on-failure --timeout 300
```

## 3. End-to-End CIFAR-10 & ImageNet Training

Shared architecture and hyperparameter definitions live in `example/cifar10/model_config.json`. Both models support `--stem=cifar --image_size=32` and `--stem=imagenet --image_size=224`, and enable zero-overhead backend-neutral CUDA Graph capture (`--cuda_graph=1`) by default on single-GPU runs.

```bash
# ResNet-18 (CIFAR stem, bs=128, 20 epochs, strict FP32, official defaults)
./build-cuda/resnet18 \
  --data_dir=<CIFAR10_DIR> \
  --device=cuda --dtype=float32 --stem=cifar --image_size=32 \
  --batch_size=128 --epochs=20 --eval_interval=1 --cuda_graph=1 \
  --lr=0.1 --momentum=0.9 --weight_decay=5e-4 --lr_decay_style=cosine \
  --save_checkpoint=example/cifar10/weights/resnet18_ckpt

# MobileNetV2 (width_mult=1.0, dropout=0.2, CIFAR stem, bs=128, 20 epochs, strict FP32)
./build-cuda/mobilenet_v2 \
  --data_dir=<CIFAR10_DIR> \
  --device=cuda --dtype=float32 --stem=cifar --image_size=32 \
  --batch_size=128 --epochs=20 --eval_interval=1 --cuda_graph=1 \
  --lr=0.1 --momentum=0.9 --weight_decay=5e-4 --lr_decay_style=cosine

# Mixed-Precision BF16 (sub-second epochs on RTX 5090: ~0.92 s/ep R18, ~0.81 s/ep MV2)
./build-cuda/resnet18 --data_dir=<CIFAR10_DIR> --device=cuda --dtype=bfloat16 --epochs=20 --cuda_graph=1
./build-cuda/mobilenet_v2 --data_dir=<CIFAR10_DIR> --device=cuda --dtype=bfloat16 --epochs=20 --cuda_graph=1

# ImageNet 224x224 Stem Synthetic Benchmark
./build-cuda/resnet18 --device=cuda --dtype=bfloat16 --stem=imagenet --image_size=224 --batch_size=32 --synthetic --num_iteration=120 --log_interval=60 --eval_interval=0 --cuda_graph=1
```

## 4. Bit-Exact Checkpoint Resume (Including CUDA Graph & Dropout)

Lock `INFINITRAIN_CUBLASLT_TUNE=0` and `--lr_decay_iters` for cross-process, cross-architecture (`sm_89` / `sm_120`) `0`-byte-diff deterministic resume (persists model parameters, BN running stats, `num_batches_tracked`, SGD momentum buffers, LR step, dataloader state, and atomic Dropout RNG counter):

```bash
INFINITRAIN_CUBLASLT_TUNE=0 ./build-cuda/mobilenet_v2 \
  --data_dir=<CIFAR10_DIR> --device=cuda --dtype=bfloat16 --cuda_graph=1 \
  --lr_decay_iters=10 --num_iteration=5 --dropout=0.2 \
  --save_checkpoint=example/cifar10/weights/mv2_ckpt

INFINITRAIN_CUBLASLT_TUNE=0 ./build-cuda/mobilenet_v2 \
  --data_dir=<CIFAR10_DIR> --device=cuda --dtype=bfloat16 --cuda_graph=1 \
  --lr_decay_iters=10 --num_iteration=10 --dropout=0.2 \
  --resume_checkpoint=example/cifar10/weights/mv2_ckpt
```

## 5. Multi-GPU DDP Training (2x RTX 5090)

> **Consumer RTX 5090 (`sm_120`) NCCL Note**: Container images shipping `NCCL 2.25.1` can fail on consumer Blackwell (`enqueue.cc:1500 invalid argument` due to `82,240 B > 79,856 B` shared memory limit). Upgrade to or `LD_PRELOAD` official `libnccl.so.2` from `nvidia-nccl-cu12 >= 2.26.5`, and avoid setting `NCCL_SHM_USE_CUDA_MEMCPY=1` on cross-NUMA `SYS` topologies.

```bash
# Multi-thread 2-GPU launch with shard index verification
./build-cuda/resnet18 --data_dir=<CIFAR10_DIR> --device=cuda --dtype=float32 \
  --batch_size=128 --nthread_per_process=2 --print_shard_indices=true
./build-cuda/mobilenet_v2 --data_dir=<CIFAR10_DIR> --device=cuda --dtype=float32 \
  --batch_size=128 --nthread_per_process=2 --print_shard_indices=true

# Multi-process 2-GPU launch (via mpirun / torchrun env vars)
mpirun -np 2 ./build-cuda/resnet18 --data_dir=<CIFAR10_DIR> --device=cuda --print_shard_indices=true
```

## 6. PyTorch Strict FP32 Alignment & Reference Benchmark

```bash
python3 example/cifar10/align_pytorch.py verify_matrix \
  --build_dir=build-cuda \
  --data_dir=<CIFAR10_DIR> \
  --out_dir=example/cifar10/weights/align_matrix \
  --devices=cpu,cuda

python3 example/cifar10/align_pytorch.py benchmark_pytorch \
  --device=cuda --dtype=float32 --batch_sizes=32,64,128,256
```

## 7. Verified RTX 5090 Performance Summary (V26, Zero cuDNN)

Measured on NVIDIA GeForce RTX 5090 32 GB (`sm_120`, CUDA 12.8.61) against PyTorch 2.6.0 + cuDNN 9 (`cudnn.benchmark=True`, `set_to_none=True`):

| Model & Dataset | Precision (`bs`) | PyTorch 2.6 + cuDNN 9 | InfiniTrain V26 Graph | Speedup vs PT | 20ep CIFAR-10 Acc (Wall Time) |
|---|---|---|---|---|---|
| ResNet-18 CIFAR `32x32` | FP32 (`128`) | 13,291 img/s | **19,003 img/s** | **143.0%** | **92.13%** (`61.1 s` vs PT `83.5 s`) |
| ResNet-18 CIFAR `32x32` | BF16 (`128` / `256`) | 21,206 / 22,520 | **55,979 / 60,821** (`sm_120`) | **264.0% / 270.1%** | **92.04%** (`23.2 s`, `0.92 s/ep`) |
| MobileNetV2 CIFAR `32x32` | FP32 (`128`) | 9,487 img/s | **24,871 img/s** (`sm_120`) | **262.2%** | **91.38%** (`47.9 s` vs PT `117.4 s`) |
| MobileNetV2 CIFAR `32x32` | BF16 (`128` / `32`) | 10,862 / 2,744 | **63,210 / 34,427** | **581.9% / 1,254.6%** | **91.17%** (`21.2 s`, `0.81 s/ep`) |
| ResNet-18 / MV2 ImageNet `224x224` | BF16 (`32`) | 4,954 / 2,771 | **8,252 / 7,550** | **166.6% / 272.5%** | — |

## 8. Pure CUDA/PTX Kernel & Ablation Controls

All kernels default to strict IEEE FP32 (when `--dtype=float32`) or BF16 TensorCore PTX paths (`Winograd36`, `Direct1x1`, `DirectS2`, `DirectStem`, `FusedBnDwBn`, `FusedBnReluConv3x3`) with zero cuDNN dependency. Optional environment toggles support reproducible single-variable ablations:

- `INFINITRAIN_CONV2D_ALGO={winograd4|winograd2|im2col|naive}` (default `winograd4`: Cook-Toom Winograd `F(4x4, 3x3)` with L2-aware `V`-cache & pure PTX `Winograd36` Batched GEMM)
- `INFINITRAIN_DISABLE_FUSION=1` (disables cross-layer `FusedBnDwBn`, `FusedBnReluConv3x3`, `FusedBN+Add/ReLU` for ablation comparisons)
- `INFINITRAIN_ALLOW_TF32=1` (opt-in TF32 TensorCore GEMM/PTX path in FP32 mode; disabled by default to preserve strict IEEE FP32 alignment)
- `INFINITRAIN_CUBLASLT_TUNE=0` (locks deterministic cuBLASLt heuristic `#0` for Bit-Exact cross-process reproducibility; default `1` enables post-warmup autotuning)
