#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

build=build-baseline-cuda-gcc13
torch_python="${TORCH_BENCH_PYTHON:-$HOME/.venvs/infinilm-torch-cu128/bin/python}"
test -x "$torch_python"
export OMP_NUM_THREADS=2 NVIDIA_TF32_OVERRIDE=0
export INFINI_TRAIN_CUDA_CONV2D_GEMM=1 INFINI_TRAIN_CUDA_CONV2D_BATCH_WGRAD=1
export INFINI_TRAIN_CUDA_CONV2D_WORKSPACE_MIB=64
cmake --build "$build" --target cifar10_resnet18 -j3
for batch in 64 128; do
  for mode in 0 1; do
    export INFINI_TRAIN_CUDA_CONV2D_DIRECT_WGRAD_PACK="$mode"
    out="$build/wgrad-pack-benchmark/batch-$batch-mode-$mode"
    "$build/cifar10_resnet18" --model=resnet18 --device=cuda \
      --dataset=data/cifar-10-batches-bin --batch_size="$batch" --seed=42 \
      --benchmark_dir="$out" --benchmark_warmup=5 --benchmark_steps=20 \
      --benchmark_repeats=3 --lr=0.01 --momentum=0.9 --weight_decay=0.0005
    "$torch_python" example/cifar10/benchmark_torch.py "$out" \
      --model=resnet18 --device=cuda --threads=2 --warmup=5 --steps=20 \
      --repeats=3 --lr=0.01 --momentum=0.9 --weight-decay=0.0005
  done
done
