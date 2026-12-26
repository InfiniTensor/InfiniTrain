#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
  export PATH="$VIRTUAL_ENV/bin:$PATH"
elif [[ -x "$root/.venv/bin/python" ]]; then
  export PATH="$root/.venv/bin:$PATH"
elif [[ -x "$root/../.cpu-env/bin/python" ]]; then
  export PATH="$root/../.cpu-env/bin:$PATH"
fi
python_bin=${PYTHON:-python3}
build_dir=${CIFAR_BUILD_DIR:-build/cpu}
exe="$build_dir/cifar10"
action=${1:-help}
if (($#)); then shift; fi
# Reuse large CPU activation buffers across steps on glibc. Scope this to
# the example processes, including the matching PyTorch benchmark.
case "$action" in
  train|train-precision|pipeline|benchmark|torch)
    if [[ "$OSTYPE" == linux* && "${CIFAR_CPU_REUSE:-1}" == 1 ]]; then
      export MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-268435456}"
      export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-1073741824}"
    fi
    ;;
esac
case "$action" in
  build)
    if [[ -n "${CIFAR_MKL_PREFIX:-}" ]]; then
      math_args=(-DUSE_SLEEF_NEON=OFF -DUSE_MKL_AVX2=ON "-DMKL_DIR=$CIFAR_MKL_PREFIX/lib/cmake/mkl"
                  "-Dsleef_DIR=${CIFAR_SLEEF_PREFIX:?Also set CIFAR_SLEEF_PREFIX}/lib/cmake/sleef")
    elif [[ -n "${CIFAR_SLEEF_PREFIX:-}" ]]; then
      math_args=(-DUSE_MKL_AVX2=OFF -DUSE_SLEEF_NEON=ON "-Dsleef_DIR=$CIFAR_SLEEF_PREFIX/lib/cmake/sleef")
    else
      math_args=(-DUSE_MKL_AVX2=OFF -DUSE_SLEEF_NEON=OFF)
    fi
    cmake -S . -B "$build_dir" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_SCAN_FOR_MODULES=OFF -DUSE_CUDA=OFF -DUSE_NCCL=OFF "-DUSE_OMP=${CIFAR_USE_OMP:-OFF}" \
      -DBUILD_TEST=ON -DBUILD_TESTING=OFF -DEIGEN_BUILD_DOC=OFF "${math_args[@]}"
    cmake --build "$build_dir" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-6}" "$@"
    ;;
  data) exec "$python_bin" example/cifar10/scripts/prepare_data.py "$@";;
  prepare-math) exec "$python_bin" example/cifar10/scripts/prepare_cpu_math.py "$@";;
  train-precision) exec "$python_bin" example/cifar10/scripts/train_precision.py --device cpu --binary "$exe" "$@";;
  pipeline) exec "$python_bin" example/cifar10/scripts/run_pipeline.py --binary "$exe" "$@";;
  train|eval|init|batch|probe|operator|shards) exec "$exe" "--mode=$action" "$@";;
  smoke)
    for model in resnet18 mobilenetv2; do
      "$exe" --mode=train --model="$model" --epochs=2 --train_limit=65 --test_limit=33 \
        --batch=16 --lr=0.01 --checkpoint="$build_dir/smoke/$model.ckpt" "$@"
    done
    ;;
  verify) exec "$python_bin" example/cifar10/scripts/verify_cpu.py --binary "$exe" "$@";;
  benchmark) exec "$python_bin" example/cifar10/scripts/benchmark_cpu.py --binary "$exe" "$@";;
  torch) exec "$python_bin" example/cifar10/scripts/torch_reference.py "$@";;
  verify-overflow) exec "$python_bin" example/cifar10/scripts/verify_overflow.py --device cpu --binary "$exe" "$@";;
  regression) exec ctest --test-dir "$build_dir" -L cpu --output-on-failure "$@";;
  *) echo "Usage: $0 {pipeline|build|prepare-math|data|smoke|train|train-precision|eval|init|batch|probe|operator|shards|verify|verify-overflow|benchmark|torch|regression} [options]"
     [[ "$action" == help ]];;
esac
