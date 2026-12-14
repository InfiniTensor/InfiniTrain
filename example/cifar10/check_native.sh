#!/usr/bin/env bash
# Run all cases even if a numerical tolerance fails. Build errors are fatal.
set -euo pipefail
cd "$(dirname "$0")/../.."
device="${1:-cuda}"
python="${TORCH_BENCH_PYTHON:-$HOME/.venvs/infinilm-torch-cu128/bin/python}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NVIDIA_TF32_OVERRIDE=0
case "$device" in
  cpu)
    export INFINI_TRAIN_CPU_BATCHNORM_FUSED=1
    export INFINI_TRAIN_CPU_CONV2D_EIGEN="${INFINI_TRAIN_CPU_CONV2D_EIGEN:-1}" ;;
  cuda)
    export INFINI_TRAIN_CUDA_CONV2D_CUDNN=0 INFINI_TRAIN_CUDA_BATCHNORM_CUDNN=0
    export INFINI_TRAIN_CUDA_CONV2D_GEMM=1 INFINI_TRAIN_CUDA_CONV2D_BATCH_WGRAD=1
    export INFINI_TRAIN_CUDA_CONV2D_DIRECT_WGRAD_PACK=1 INFINI_TRAIN_CUDA_BATCHNORM_FUSED=1
    export INFINI_TRAIN_CUDA_CONV2D_COLUMNS3X3=1 INFINI_TRAIN_CUDA_CONV2D_WORKSPACE_MIB=64
    export INFINI_TRAIN_CUDA_MERGE_GEMM="${INFINI_TRAIN_CUDA_MERGE_GEMM:-1}"
    export INFINI_TRAIN_CUDA_DEPTHWISE_REDUCE=1 ;;
  *) echo 'Expected cpu or cuda' >&2; exit 2 ;;
esac
build="build-baseline-$device-gcc13"
root="${AUDIT_DIR:-$build/native-audit-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$root"
env | grep '^INFINI_TRAIN_\(CPU_\|CUDA_\)' | sort > "$root/settings.txt"
failed=0
for model in resnet18 mobilenet_v2; do
  for batch in ${AUDIT_BATCHES:-1 8}; do
    out="$root/$model-b$batch"
    echo "$out"
    args=(--device="$device" --model="$model" --dataset=data/cifar-10-batches-bin
          --batch_size="$batch" --lr=0.01 --seed=42)
    "$build/cifar10_resnet18" "${args[@]}" --steps=1 --parity_dir="$out" > "$out.log" 2>&1
    "$python" example/cifar10/torch_parity.py "$out" --model="$model" \
      --infinitrain-device "$device" --reference-device "$device" --lr 0.01 || failed=1
    if [[ "$batch" == 1 ]]; then continue; fi
    "$build/cifar10_resnet18" "${args[@]}" --benchmark_dir="$out-trace" \
      --benchmark_warmup=0 --benchmark_steps=5 --benchmark_repeats=1 \
      --benchmark_loss_trace --momentum=0.9 --weight_decay=0.0005
    "$python" example/cifar10/benchmark_torch.py "$out-trace" --model="$model" \
      --device="$device" --warmup=0 --steps=5 --repeats=1 --check-loss || failed=1
  done
done
exit "$failed"
