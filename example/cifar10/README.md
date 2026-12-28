# InfiniTrain CIFAR-10 Vision Training Example

This example provides end-to-end training, evaluation, checkpoint resume,
2-GPU DDP, PyTorch numerical alignment, and performance benchmarking for
**CIFAR-10 ResNet-18** and **MobileNetV2 (`width_mult=1.0`)** in InfiniTrain.

## 1. Build (CPU & NVIDIA CUDA / RTX 5090 `sm_120`)

### CPU-only build (also runs CI-compatible tests with CUDA tests skipped)
```bash
cmake -S . -B build-cpu -G Ninja \
  -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DBUILD_TEST=ON
cmake --build build-cpu -j
ctest --test-dir build-cpu -L cpu --output-on-failure
```

### NVIDIA RTX 5090 (`sm_120`, CUDA >= 12.8, optional cuDNN)
```bash
cmake -S . -B build-cuda -G Ninja \
  -DUSE_CUDA=ON -DUSE_CUDNN=ON -DUSE_NCCL=ON -DBUILD_TEST=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build-cuda -j
ctest --test-dir build-cuda --output-on-failure
```
- Pass `-DUSE_CUDNN=OFF` (or `--conv_backend=im2col` / `--conv_backend=naive`)
  to run and benchmark the custom CUDA `im2col + cuBLAS GEMM + Depthwise` or
  naive baseline kernels.
- For CUDA >= 12.8, if `CMAKE_CUDA_ARCHITECTURES` is left unset, CMake
  automatically builds `"75;80;90;120"`.

## 2. Dataset Layout (Offline Binary Format)

Place the official CIFAR-10 binary archive (`cifar-10-binary.tar.gz`) extracted
into a directory containing:
```text
<cifar10_dir>/
  data_batch_1.bin
  data_batch_2.bin
  data_batch_3.bin
  data_batch_4.bin
  data_batch_5.bin
  test_batch.bin
```
(A nested `<cifar10_dir>/cifar-10-batches-bin/` folder is also auto-detected.)

## 3. Baseline 20-Epoch Training (ResNet-18 & MobileNetV2)

```bash
# ResNet-18 (CIFAR-10, bs=128, 20 epochs, SGD momentum=0.9 wd=5e-4, Cosine LR 0.1)
./build-cuda/cifar10 \
  --dataset=/path/to/cifar-10-batches-bin \
  --model=resnet18 --device=cuda --batch_size=128 --epochs=20 \
  --lr=0.1 --momentum=0.9 --weight_decay=5e-4 --lr_decay_style=cosine \
  --augment=true --save=./ckpts/resnet18

# MobileNetV2 (width_mult=1.0)
./build-cuda/cifar10 \
  --dataset=/path/to/cifar-10-batches-bin \
  --model=mobilenetv2 --width_mult=1.0 --device=cuda --batch_size=128 --epochs=20 \
  --lr=0.1 --momentum=0.9 --weight_decay=5e-4 --lr_decay_style=cosine \
  --augment=true --save=./ckpts/mobilenetv2
```

## 4. Checkpoint Resume Verification
```bash
# Train epochs 1..5 and save
./build-cuda/cifar10 --dataset=/path/to/cifar-10-batches-bin --model=resnet18 \
  --device=cuda --epochs=10 --stop_after_epoch=5 --save=./ckpts/resume_test

# Resume from epoch 5 through epoch 10
./build-cuda/cifar10 --dataset=/path/to/cifar-10-batches-bin --model=resnet18 \
  --device=cuda --epochs=10 --load=./ckpts/resume_test/epoch_005
```

## 5. 2-GPU DDP Training & Verification
```bash
# Verify distinct-input gradient synchronization (synced error <= 1e-5, unsynced bypass > 1e-3)
./build-cuda/infini_run --nproc_per_node=2 ./build-cuda/cifar10 \
  --model=resnet18 --device=cuda --verify_ddp_grad_sync

# Run 2-GPU DDP training & dump per-rank sample indices for sharding verification
./build-cuda/infini_run --nproc_per_node=2 ./build-cuda/cifar10 \
  --dataset=/path/to/cifar-10-batches-bin --model=resnet18 --device=cuda \
  --batch_size=128 --epochs=20 --log_shard_dir=./ddp_shards --save=./ckpts/ddp
python3 example/cifar10/scripts/verify_ddp_sharding.py \
  --total_samples=50000 --files ./ddp_shards/shard_rank_0.txt ./ddp_shards/shard_rank_1.txt
```

## 6. PyTorch Numerical Alignment & Performance Comparison
```bash
# Export PyTorch reference (CPU or CUDA)
python3 example/cifar10/scripts/align_verify.py export \
  --model resnet18 --device cuda --batch_size 8 --resolution 32 --steps 5 \
  --out_dir ./align/resnet18_cuda_bs8

# Run InfiniTrain with identical weights & inputs
./build-cuda/cifar10 --model=resnet18 --device=cuda --align_steps=5 \
  --align_ref_dir=./align/resnet18_cuda_bs8 \
  --align_out_dir=./align/resnet18_cuda_bs8_it

# Compare and verify all Section 4.5 thresholds
python3 example/cifar10/scripts/align_verify.py compare \
  --ref_dir ./align/resnet18_cuda_bs8 \
  --infinitrain_dir ./align/resnet18_cuda_bs8_it --device cuda
```
