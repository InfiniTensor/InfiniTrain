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
case "$action" in
  build)
    cmake -S . -B "$build_dir" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_SCAN_FOR_MODULES=OFF -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DUSE_OMP=OFF \
      -DBUILD_TEST=ON -DBUILD_TESTING=OFF -DEIGEN_BUILD_DOC=OFF
    cmake --build "$build_dir" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-6}" "$@"
    ;;
  data) exec "$python_bin" example/cifar10/scripts/prepare_data.py "$@";;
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
  regression) exec ctest --test-dir "$build_dir" -L cpu --output-on-failure "$@";;
  *) echo "Usage: $0 {pipeline|build|data|smoke|train|eval|init|batch|probe|operator|shards|verify|benchmark|torch|regression} [options]"
     [[ "$action" == help ]];;
esac
