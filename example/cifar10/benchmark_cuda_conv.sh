#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
build=build-baseline-cuda-gcc13
export OMP_NUM_THREADS=2
export NVIDIA_TF32_OVERRIDE=0
mkdir -p "$build/conv-benchmark"
cmake --build "$build" --target cifar10_resnet18 -j3

# Run each path in a fresh process with the same real batches and settings.
# These are end-to-end measurements including first-step initialization.
for batch in 32 64 128; do
  for mode in 0 1; do
    INFINI_TRAIN_CUDA_CONV2D_GEMM="$mode" \
      "$build/cifar10_resnet18" \
      --model=resnet18 --dataset=data/cifar-10-batches-bin --device=cuda \
      --batch_size="$batch" --steps=20 --epochs=1 --seed=42 \
      --lr=0.01 --momentum=0.9 --weight_decay=0.0005 \
      2>&1 | tee "$build/conv-benchmark/batch-$batch-mode-$mode.log"
  done
done
