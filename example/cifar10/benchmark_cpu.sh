#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
build=build-baseline-cpu-gcc13
python="${TORCH_BENCH_PYTHON:-$HOME/.venvs/infinilm-torch-cu128/bin/python}"
root="${BENCHMARK_OUTPUT_DIR:-$build/cpu-matrix-$(date +%Y%m%d-%H%M%S)}"
export OMP_NUM_THREADS="${CPU_THREADS:-2}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export INFINI_TRAIN_CPU_CONV2D_EIGEN=1 INFINI_TRAIN_CPU_BATCHNORM_FUSED=1
warmup="${WARMUP:-1}"
steps="${STEPS:-1}"
repeats="${REPEATS:-3}"
mkdir -p "$root"
lscpu > "$root/cpu.txt"
for model in resnet18 mobilenet_v2; do
  for batch in ${BENCHMARK_BATCHES:-32 64 128 256}; do
    out="$root/$model-b$batch"
    echo "$out"
    "$build/cifar10_resnet18" --model="$model" --device=cpu \
      --dataset=data/cifar-10-batches-bin --batch_size="$batch" --seed=42 \
      --benchmark_dir="$out" --benchmark_warmup="$warmup" --benchmark_steps="$steps" \
      --benchmark_repeats="$repeats" --lr=0.01 --momentum=0.9 --weight_decay=0.0005
    "$python" example/cifar10/benchmark_torch.py "$out" --model="$model" \
      --device=cpu --threads="$OMP_NUM_THREADS" --warmup="$warmup" --steps="$steps" \
      --repeats="$repeats" --lr=0.01 --momentum=0.9 --weight-decay=0.0005
  done
done
