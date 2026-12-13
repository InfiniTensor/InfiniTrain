# CIFAR-10 Vision Training Examples (ResNet-18 & MobileNetV2)

This directory provides end-to-end CIFAR-10 training, evaluation, checkpoint resume, multi-GPU DDP, and PyTorch numerical alignment tools for **ResNet-18** and **MobileNetV2** in InfiniTrain.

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

### RTX 5090 (CUDA 12.8+, `sm_120`, Single-GPU / DDP)

```bash
# Single-GPU / Multi-GPU DDP (enable USE_NCCL=ON for 2-GPU DDP)
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=ON \
  -DUSE_NCCL=ON \
  -DBUILD_TEST=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build --parallel "$(nproc)" --target resnet18 mobilenet_v2
```

### CPU-Only Build & Tests

```bash
cmake -S . -B build-cpu-test \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=OFF \
  -DUSE_NCCL=OFF \
  -DBUILD_TEST=ON
cmake --build build-cpu-test --parallel "$(nproc)"
ctest --test-dir build-cpu-test --output-on-failure
```

## 3. Benchmark Training (Official Defaults)

Shared architecture and hyperparameter definitions live in `example/cifar10/model_config.json`.

```bash
# ResNet-18 (CIFAR stem, bs=128, 20 epochs, FP32, SGD momentum=0.9 wd=5e-4 cosine lr=0.1)
./build/resnet18 \
  --data_dir=<CIFAR10_DIR> \
  --device=cuda --dtype=float32 --stem=cifar \
  --batch_size=128 --epochs=20 \
  --lr=0.1 --momentum=0.9 --weight_decay=5e-4 --lr_decay_style=cosine \
  --save_checkpoint=example/cifar10/weights/resnet18_ckpt

# MobileNetV2 (width_mult=1.0, CIFAR stem, bs=128, 20 epochs, FP32)
./build/mobilenet_v2 \
  --data_dir=<CIFAR10_DIR> \
  --device=cuda --dtype=float32 --stem=cifar \
  --batch_size=128 --epochs=20 \
  --lr=0.1 --momentum=0.9 --weight_decay=5e-4 --lr_decay_style=cosine

# Mixed-Precision BF16 (Autocast)
./build/resnet18 --data_dir=<CIFAR10_DIR> --device=cuda --dtype=bfloat16 --epochs=20
```

## 4. Checkpoint Resume

```bash
./build/resnet18 \
  --data_dir=<CIFAR10_DIR> --device=cuda --epochs=20 \
  --resume_checkpoint=example/cifar10/weights/resnet18_ckpt
```

## 5. 2-GPU DDP Training (ResNet-18 & MobileNetV2)

```bash
# Multi-thread 2-GPU launch
./build/resnet18 --data_dir=<CIFAR10_DIR> --device=cuda --nthread_per_process=2 --print_shard_indices=true
./build/mobilenet_v2 --data_dir=<CIFAR10_DIR> --device=cuda --nthread_per_process=2 --print_shard_indices=true

# Multi-process 2-GPU launch (via mpirun / torchrun env vars)
mpirun -np 2 ./build/resnet18 --data_dir=<CIFAR10_DIR> --device=cuda --print_shard_indices=true
```

## 6. PyTorch Alignment Matrix & Reference Benchmark

```bash
python3 example/cifar10/align_pytorch.py verify_matrix \
  --build_dir=build \
  --data_dir=<CIFAR10_DIR> \
  --out_dir=example/cifar10/weights/align_matrix \
  --devices=cpu,cuda

python3 example/cifar10/align_pytorch.py benchmark_pytorch \
  --device=cuda --dtype=float32 --batch_sizes=32,64,128,256
```

## 7. Pure Self-Written CUDA Kernel Ablation Controls

All vision operators use pure self-written CUDA + cuBLAS kernels (zero cuDNN dependency) and default to strict IEEE FP32 for exact numerical alignment. Optional environment toggles enable reproducible single-variable ablations:

- `INFINITRAIN_CONV2D_ALGO={winograd|im2col|naive}` (default `winograd`: Winograd `F(2x2, 3x3)` for `3x3 s=1 p=1` with `C_in, C_out >= 32`, shared-memory halo-tiled Depthwise 3x3, and vectorized 1x1 flat GEMM)
- `INFINITRAIN_DISABLE_FUSION=1` (disables fused `BatchNorm2d+ReLU(6)` and `Add+ReLU` for ablation comparison)
- `INFINITRAIN_ALLOW_TF32=1` (opt-in TF32 Tensor Core math in FP32 GEMM; disabled by default to preserve strict IEEE FP32 alignment)
