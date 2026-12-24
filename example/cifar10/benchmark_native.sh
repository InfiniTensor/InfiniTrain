#!/usr/bin/env bash
# ResNet-18 FP32 on the native CUDA + cuBLAS path. No cuDNN in InfiniTrain.
set -euo pipefail
cd "$(dirname "$0")/../.."
export INFINI_TRAIN_CUDA_CONV2D_CUDNN=0 INFINI_TRAIN_CUDA_BATCHNORM_CUDNN=0
export INFINI_TRAIN_CUDA_CONV2D_BATCH_WGRAD=1
export INFINI_TRAIN_CUDA_CONV2D_DIRECT_WGRAD_PACK=1
export INFINI_TRAIN_CUDA_BATCHNORM_CHANNEL_MEAN=1
export INFINI_TRAIN_CUDA_CONV2D_WORKSPACE_MIB=64
export BENCHMARK_BATCHES="${BENCHMARK_BATCHES:-64 128}"
root="${BENCHMARK_OUTPUT_DIR:-build-baseline-cuda-gcc13/native-$(date +%Y%m%d-%H%M%S)}"
for variant in "${@:-combined}"; do
  export INFINI_TRAIN_CUDA_MERGE_GEMM=0
  case "$variant" in
    baseline) fused=0; columns=0 ;;
    bn)       fused=1; columns=0 ;;
    columns)  fused=0; columns=1 ;;
    combined) fused=1; columns=1 ;;
    merged) fused=1; columns=1; export INFINI_TRAIN_CUDA_MERGE_GEMM=1 ;;
    *) echo "Expected baseline, bn, columns, combined or merged" >&2; exit 2 ;;
  esac
  echo "variant=$variant output=$root/$variant"
  BENCHMARK_OUTPUT_DIR="$root/$variant" \
    INFINI_TRAIN_CUDA_BATCHNORM_FUSED="$fused" \
    INFINI_TRAIN_CUDA_CONV2D_COLUMNS3X3="$columns" \
    bash example/cifar10/benchmark_local.sh
done
