#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
python_bin=${PYTHON:-python3}
build_dir=${CIFAR_GPU_BUILD_DIR:-build/cuda}
exe="$build_dir/cifar10"
action=${1:-help}
if (($#)); then shift; fi
export NCCL_DEBUG=WARN
export NVIDIA_TF32_OVERRIDE=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
case "$action" in
  build)
    arch=${CUDAARCHS:-native}
    cmake_args=()
    if [[ -n "${NCCL_ROOT:-}" ]]; then cmake_args+=("-DNCCL_ROOT=$NCCL_ROOT"); fi
    if [[ -n "${CUDNN_INCLUDE_DIR:-}" ]]; then cmake_args+=("-DCUDNN_INCLUDE_DIR=$CUDNN_INCLUDE_DIR"); fi
    if [[ -n "${CUDNN_LIBRARY:-}" ]]; then cmake_args+=("-DCUDNN_LIBRARY=$CUDNN_LIBRARY"); fi
    cmake -S . -B "$build_dir" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_SCAN_FOR_MODULES=OFF -DCMAKE_CUDA_ARCHITECTURES="$arch" \
      -DUSE_CUDA=ON -DUSE_CUDNN=ON -DUSE_NCCL=ON -DUSE_OMP=OFF -DUSE_NVTX="${CIFAR_PROFILE_NVTX:-OFF}" \
      -DBUILD_TEST=ON -DBUILD_TESTING=OFF -DEIGEN_BUILD_DOC=OFF "${cmake_args[@]}"
    cmake --build "$build_dir" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-8}" "$@"
    ;;
  capture) exec example/cifar10/scripts/capture_timeline.sh "$@";;
  data) exec "$python_bin" example/cifar10/scripts/prepare_data.py "$@";;
  train|eval|init|batch|probe|operator|shards) exec "$exe" --device=cuda "--mode=$action" "$@";;
  verify)
    export TORCH_CUDNN_V8_API_DISABLED=1 DISABLE_ADDMM_CUDA_LT=1
    exec "$python_bin" example/cifar10/scripts/verify_cpu.py --device cuda --binary "$exe" "$@";;
  benchmark) exec "$python_bin" example/cifar10/scripts/benchmark_cpu.py --device cuda --binary "$exe" "$@";;
  train-precision|benchmark-precision|compare-precision|verify-resume)
    exec "$python_bin" "example/cifar10/scripts/${action//-/_}.py" --binary "$exe" "$@";;
  verify-overflow) exec "$python_bin" example/cifar10/scripts/verify_overflow.py --device cuda --binary "$exe" "$@";;
  regression) exec ctest --test-dir "$build_dir" -L cuda --output-on-failure "$@";;
  torch)
    mode=${1:?specify train, export or benchmark}
    shift
    exec "$python_bin" example/cifar10/scripts/torch_reference.py "$mode" --device cuda "$@";;
  pipeline) exec "$python_bin" example/cifar10/scripts/run_pipeline.py --device cuda --binary "$exe" "$@";;
  *) echo "Usage: $0 {pipeline|build|capture|data|train|eval|init|batch|probe|operator|shards|verify|verify-overflow|benchmark|regression|torch|train-precision|benchmark-precision|compare-precision|verify-resume} [options]"
     [[ "$action" == help ]];;
esac
