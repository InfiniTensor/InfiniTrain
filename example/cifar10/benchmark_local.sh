#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
torch_python="${TORCH_BENCH_PYTHON:-$HOME/.venvs/infinilm-torch-cu128/bin/python}"
test -x "$torch_python"
"$torch_python" -c 'import torch; print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version()); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(), torch.cuda.get_arch_list())'

export OMP_NUM_THREADS=2
export NVIDIA_TF32_OVERRIDE=0
export INFINI_TRAIN_CUDA_CONV2D_GEMM=1
export INFINI_TRAIN_CUDA_CONV2D_WORKSPACE_MIB="${INFINI_TRAIN_CUDA_CONV2D_WORKSPACE_MIB:-64}"
build=build-baseline-cuda-gcc13
read -r -a batches <<< "${BENCHMARK_BATCHES:-32 64 128}"
output_root="${BENCHMARK_OUTPUT_DIR:-$build/resident-benchmark}"
cmake --build "$build" --target cifar10_resnet18 -j3
for batch in "${batches[@]}"; do
  out="$output_root/batch-$batch"
  "$build/cifar10_resnet18" --model=resnet18 --device=cuda \
    --dataset=data/cifar-10-batches-bin --batch_size="$batch" \
    --benchmark_dir="$out" --benchmark_warmup=5 --benchmark_steps=20 \
    --benchmark_repeats=3 --lr=0.01 --momentum=0.9 --weight_decay=0.0005
  "$torch_python" example/cifar10/benchmark_torch.py "$out" \
    --model=resnet18 --device=cuda --threads=2 --warmup=5 --steps=20 \
    --repeats=3 --lr=0.01 --momentum=0.9 --weight-decay=0.0005
done
