# CIFAR-10 Vision Training (ResNet-18 & MobileNetV2)

End-to-end vision training example for **InfiniTrain**, supporting **CIFAR-10 ResNet-18** and **MobileNetV2 (`width_mult=1.0`)** on both CPU and NVIDIA CUDA (single-GPU and multi-GPU NCCL DDP via `infini_run`), without requiring cuDNN as a build or runtime dependency.

## Architecture & Key Components

- **Framework Extensions (`infini_train/`)**:
  - `Module::Train(bool)` / `Eval()` / `is_training()`, `NamedBuffers()`, and `Module::To(DataType)` preserving non-floating buffers (e.g., `kINT64` `num_batches_tracked`)
  - `nn::vision` unified layout & contiguity checks (`nn/vision_utils.{h,cc}`)
  - `nn::init::KaimingNormal`
  - `optimizers::SGD(lr, momentum, weight_decay)` with backward-compatible empty `StateDict()` when `momentum == 0` and vectorized `SGDAccumulateGrad` kernels
  - `Checkpoint` / `SavePlanner` support for `sgd.` optimizer states and `TrainerState{epoch, rng_state}` for bit-exact checkpoint resume
  - Mixed-precision `Autocast` (`Conv2d` in lower precision; `BatchNorm2d` preserves input activation dtype with FP32/FP64 internal statistics; `Linear` / `Elementwise` / `AccumulateGrad` extended with `kFLOAT16`). CPU vision execution supports `--dtype=float32` only (`bfloat16`/`float16` requires `--device=cuda` and is explicitly rejected on CPU).
- **Vision Operators (CPU + CUDA, Forward + Backward Autograd)**:
  - `Conv2d` (`infini_train/src/kernels/cuda/conv2d.cu`: `L1-637` algo/workspace & `1x1`/NHW-packed kernels, `L638-1035` Winograd `F(2x2, 3x3)`, `L1036-1761` tiled `3x3` depthwise & bias grad, `L1764-3371` host dispatch) with runtime algorithm selector `INFINI_CONV2D_ALGO=auto|winograd|packed|batched|naive` (default `auto`) and configurable L2-resident workspace chunking (`INFINI_CONV2D_WORKSPACE_MB`, default `32`):
    - **Winograd `F(2x2, 3x3)`** forward, backward-input (output-coalesced filter transform), and backward-weight transforms with power-of-two shift indexing for `3x3, stride=1, padding=1, groups=1`
    - **NHW-Packed single GEMM** with power-of-two bit-shift indexing and parity-unrolled `3x3 stride=2` `col2im`
    - **Shared-Memory Halo-Tiled 3x3 Depthwise** kernels with multi-plane small-spatial (`4x4`/`8x8`) packing, parity-unrolled `stride=2` tiled backward-input, and high-occupancy multi-image Split-N weight gradient reduction
    - **1x1 Pointwise** zero-copy direct GEMM + general grouped convolution
    - Strict IEEE FP32 GEMM by default; opt-in **`INFINI_ALLOW_TF32=1`** for TF32 TensorCore benchmarking
  - `BatchNorm2d`: Split-N block-shifted single-pass reduction (warp-level FP32 shuffle + FP64 cross-warp merge) + 128-bit vectorized forward/backward + native mixed-precision (`BF16`/`FP16` activations with `FP32` parameters & running statistics)
  - `MaxPool2d`, `AdaptiveAvgPool2d` (GAP fast path + general gather backward), 128-bit vectorized `ReLU` & `ReLU6`, `Flatten`
- **Modular CIFAR-10 Pipeline (`example/cifar10/`)**:
  - Single-source model configuration: [model_config.json](model_config.json) shared by C++ ([net.h](net.h) / [net.cc](net.cc)) and PyTorch ([scripts/model_configs.py](scripts/model_configs.py))
  - Modular runners: [main.cc](main.cc), [trainer.cc](trainer.cc), [eval_and_align.cc](eval_and_align.cc) (end-of-epoch pooled-moment DDP BatchNorm buffer sync & read-only `Evaluate()`), [grad_scaler.cc](grad_scaler.cc) (dynamic FP16 `GradScaler`). `main.cc` defaults `INFINI_CUDA_MEMPOOL_RELEASE_THRESHOLD_MB=max` (if unset) so vision training retains stream-ordered CUDA pool allocations without changing the default memory-pool policy of other InfiniTrain workloads (override via `INFINI_CUDA_MEMPOOL_RELEASE_THRESHOLD_MB=0` or a custom MB limit).
  - Native CIFAR-10 binary loader + `RandomCrop(32, padding=4)` + `RandomHorizontalFlip(0.5)` + channel `Normalize`: [dataset.h](dataset.h) / [dataset.cc](dataset.cc)
  - Deterministic double-buffered persistent-worker async prefetch `VisionDataLoader` (`--prefetch=true|false`) with exact non-overlapping DDP sharding and per-sample deterministic seeding: [vision_dataloader.h](vision_dataloader.h) / [vision_dataloader.cc](vision_dataloader.cc)
- **Extensibility & Unit Tests (`tests/`)**:
  - CPU + CUDA GTest suites covering `Module`, `SGD`, `Checkpoint`, `Conv2d`, `BatchNorm2d`, `Pooling`/`Activations`, CIFAR-10 models/dataloader, and ViT `PatchEmbed` (`Conv2d(3, 768, k=16, s=16) -> Flatten -> Linear`)

## Quick Start (Linux / CUDA)

### 1. Build & Unit Tests

Specify `-DCMAKE_CUDA_ARCHITECTURES` to match your target GPU compute capability (e.g., `120` for NVIDIA RTX 5090 / RTX PRO 6000 Blackwell with CUDA >= 12.8, `89` for L4, `75` for T4). When omitted, `CMakeLists.txt` defaults to `75;80;90` and appends `120` automatically on CUDA >= 12.8.

```bash
# CPU-only build with unit tests (CUDA tests auto-skipped)
cmake -S . -B build_cpu -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DBUILD_TEST=ON
cmake --build build_cpu -j "$(nproc)"
ctest --test-dir build_cpu --output-on-failure

# CUDA + NCCL build (e.g., RTX 5090 sm_120, CUDA >= 12.8)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=ON -DUSE_NCCL=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DBUILD_TEST=ON
cmake --build build -j "$(nproc)"
ctest --test-dir build --output-on-failure
```

### 2. Download or Mount CIFAR-10 Binary Dataset

```bash
python3 example/cifar10/scripts/download_cifar10.py --output-dir example/cifar10/data
```

In offline environments without internet access, unpack the official `cifar-10-binary.tar.gz` archive so that `data_batch_1.bin` .. `data_batch_5.bin` and `test_batch.bin` reside under `example/cifar10/data/cifar-10-batches-bin/`.

### 3. PyTorch Numerical Alignment

```bash
# Standalone operator suite (49 tensors across Conv2d/Depthwise/Groups/BN/Pool/ReLU/ReLU6)
python3 example/cifar10/scripts/export_pytorch_ref.py --mode ops --device cuda \
  --output-dir example/cifar10/weights/ops_ref_cuda
./build/cifar10 --mode=align_ops --device=cuda \
  --align_ref_dir=example/cifar10/weights/ops_ref_cuda \
  --align_out_dir=example/cifar10/weights/ops_act_cuda
python3 example/cifar10/scripts/verify_alignment.py align-ops \
  --ref-dir example/cifar10/weights/ops_ref_cuda \
  --actual-dir example/cifar10/weights/ops_act_cuda --device cuda

# Full model alignment (resnet18 or mobilenetv2; repeat with --device cpu for CPU verification)
python3 example/cifar10/scripts/export_pytorch_ref.py --mode model \
  --model resnet18 --device cuda --batch-size 8 --image-size 32 --num-steps 5 \
  --output-dir example/cifar10/weights/ref_resnet18_cuda_bs8
./build/cifar10 --mode=align --model=resnet18 --device=cuda \
  --align_ref_dir=example/cifar10/weights/ref_resnet18_cuda_bs8 \
  --align_out_dir=example/cifar10/weights/act_resnet18_cuda_bs8 --align_steps=5
python3 example/cifar10/scripts/verify_alignment.py align \
  --ref-dir example/cifar10/weights/ref_resnet18_cuda_bs8 \
  --actual-dir example/cifar10/weights/act_resnet18_cuda_bs8 --device cuda
```

### 4. 20-Epoch Training, Mixed Precision & Bit-Exact Checkpoint Resume

```bash
# ResNet-18 FP32 baseline (20 epochs, SGD momentum=0.9, wd=5e-4, cosine LR)
./build/cifar10 --mode=train --model=resnet18 --device=cuda --dtype=float32 \
  --dataset=example/cifar10/data/cifar-10-batches-bin \
  --batch_size=128 --num_epoch=20 --lr=0.1 --momentum=0.9 --weight_decay=5e-4 \
  --lr_decay_style=cosine --save=example/cifar10/weights/ckpt_resnet18 \
  --save_every_epoch=10 --save_state_dict_bin=example/cifar10/weights/resnet18_uninterrupted.bin

# Resume from Epoch 10 checkpoint and verify bit-exact equivalence
./build/cifar10 --mode=train --model=resnet18 --device=cuda --dtype=float32 \
  --dataset=example/cifar10/data/cifar-10-batches-bin \
  --batch_size=128 --num_epoch=20 --lr=0.1 --momentum=0.9 --weight_decay=5e-4 \
  --lr_decay_style=cosine --load=example/cifar10/weights/ckpt_resnet18 \
  --save_state_dict_bin=example/cifar10/weights/resnet18_resumed.bin
python3 example/cifar10/scripts/verify_alignment.py exact \
  --a example/cifar10/weights/resnet18_uninterrupted.bin \
  --b example/cifar10/weights/resnet18_resumed.bin --tol 1e-4

# Mixed precision: BF16 or FP16 (+ dynamic GradScaler enabled by default)
./build/cifar10 --mode=train --model=resnet18 --device=cuda --dtype=bfloat16 \
  --dataset=example/cifar10/data/cifar-10-batches-bin --batch_size=128 --num_epoch=20
./build/cifar10 --mode=train --model=mobilenetv2 --device=cuda --dtype=float16 \
  --grad_scaler=true --dataset=example/cifar10/data/cifar-10-batches-bin \
  --batch_size=128 --num_epoch=20
```

### 5. Multi-GPU DDP Verification & Benchmark

```bash
# 1. Split-batch gradient synchronization (rank0 == rank1 == exact mean of local grads)
./build/infini_run --nproc_per_node=2 ./build/cifar10 \
  --mode=verify_ddp_grad --model=resnet18 --device=cuda --verify_ddp_split_batch=true \
  --align_ref_dir=example/cifar10/weights/ref_resnet18_cuda_bs8 \
  --align_out_dir=example/cifar10/weights/ddp_grad_split
python3 example/cifar10/scripts/verify_alignment.py ddp-grads \
  --dir example/cifar10/weights/ddp_grad_split --world-size 2 \
  --sync-tol 1e-6 --avg-tol 1e-5 --min-local-diff 1e-4

# 2. Same-input DDP vs single-GPU gradient parity (<= 1e-5)
./build/infini_run --nproc_per_node=2 ./build/cifar10 \
  --mode=verify_ddp_grad --model=resnet18 --device=cuda --verify_ddp_split_batch=false \
  --align_ref_dir=example/cifar10/weights/ref_resnet18_cuda_bs8 \
  --align_out_dir=example/cifar10/weights/ddp_grad_same
python3 example/cifar10/scripts/verify_alignment.py exact \
  --a example/cifar10/weights/ddp_grad_same/ddp_rank_0_grads.bin \
  --b example/cifar10/weights/ddp_grad_same/ddp_rank_0_local_grads.bin --tol 1e-5

# 3. 2-GPU DDP training & disjoint sample sharding verification (50,000/50,000)
./build/infini_run --nproc_per_node=2 ./build/cifar10 \
  --mode=train --model=resnet18 --device=cuda \
  --dataset=example/cifar10/data/cifar-10-batches-bin \
  --batch_size=128 --num_epoch=20 --lr=0.1 --momentum=0.9 --weight_decay=5e-4 \
  --lr_decay_style=cosine --dump_indices_dir=example/cifar10/weights/ddp_idx
python3 example/cifar10/scripts/verify_alignment.py ddp-indices \
  --files example/cifar10/weights/ddp_idx/rank_0_epoch_0.txt \
          example/cifar10/weights/ddp_idx/rank_1_epoch_0.txt --total 50000

# 4. Conv2d algorithm ablation, TF32, & cuDNN benchmark reference toggles
INFINI_CONV2D_ALGO=auto ./build/cifar10 --mode=bench --model=resnet18 --device=cuda --dtype=bfloat16 --batch_size=128 --image_size=32
INFINI_ALLOW_TF32=1 ./build/cifar10 --mode=bench --model=resnet18 --device=cuda --dtype=float32 --batch_size=128 --image_size=32
python3 example/cifar10/scripts/benchmark_pytorch.py --model resnet18 --device cuda --dtype float32 --cudnn-benchmark --batch-size 128 --image-size 32
```

> **Blackwell (`sm_120`, RTX 5090) NCCL Troubleshooting**: Some CUDA 12.8 base container images ship system `libnccl2 2.25.1`, which may fail multi-GPU `ncclCommInitRank` on newer Blackwell drivers (e.g., Driver `610.43.02`) with `ncclUnhandledCudaError`. Upgrading to `nvidia-nccl-cu12 >= 2.32.7` (or preloading its `libnccl.so.2` via `LD_LIBRARY_PATH` / `LD_PRELOAD`) resolves `infini_run` DDP initialization cleanly.

### 6. Automated End-to-End Pipeline & CI Checks

```bash
# Run full verification suite inside a Linux GPU container
bash example/cifar10/scripts/run_container_pipeline.sh --stage all --cuda-arch 120
```

## Verified RTX 5090 Summary (`bs=128`, `32x32` unless noted)

| Check / Workload | Result | Reference / Notes |
| --- | --- | --- |
| Full CTest Suite (2x RTX 5090 / CPU-only) | **372/372** / **346/346 PASS** | Includes all upstream GPT-2/LLaMA3/MNIST + 94 vision/SGD/ckpt tests |
| Standalone Ops Alignment (CPU & CUDA) | **49/49 PASS** | Worst `op_forward max_abs <= 5.7e-6`, `op_bn_stats <= 2.4e-7` |
| 20-Epoch CIFAR-10 Accuracy (ResNet-18 / MobileNetV2) | **92.84%** (`BF16`) / **91.09%** (`FP16`) | End-to-end training: `20.4k` / `22.6k` (1-GPU), `33.5k` / `40.0k img/s` (2-GPU DDP); resume `0.000e+00` |
| ResNet-18 Throughput (`FP32` / `TF32` / `BF16` / `FP16`) | **7,165** / **13,262** / **20,966** / **24,570 img/s** | `BF16` = **108.4%**, `FP16` = **158.1%** of PyTorch `torch.amp` (default `cudnn.benchmark=False`); `2x DDP 224x224` = **1.995x** scaling |
| MobileNetV2 Throughput (`FP32` / `TF32` / `BF16` / `FP16`) | **9,512** / **14,860** / **23,576** / **22,965 img/s** | `BF16` = **193.7%**, `FP16` = **197.1%** (DDP 1-GPU peak `23,766` = **203.9%**) of PyTorch `torch.amp` without cuDNN; `2x DDP FP16` = **42,318 img/s** |

## Compliance & Reference

- Contest Honor Code: [HONOR_CODE.md](HONOR_CODE.md)
- External References & Attribution: [REFERENCE.md](REFERENCE.md)
