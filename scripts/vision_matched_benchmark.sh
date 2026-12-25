#!/usr/bin/env bash
# Measure 3 independent processes per implementation and model/batch point.
# Use vision_match_cudnn.sh to bind the reference cuDNN before starting.
set -euo pipefail
dest=${1:?provide a new result directory}
bin=${CIFAR10_BIN:-./build/cifar10}
test -x "$bin"
mkdir -p "$(dirname "$dest")"
mkdir "$dest"
export NVIDIA_TF32_OVERRIDE=0 INFINITRAIN_ALLOW_TF32=0 INFINITRAIN_DETERMINISTIC=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 GLOG_logtostderr=1
# Pin 1024 MiB workspace and BN=3 for T4 reproducibility (env-overridable).
export INFINITRAIN_CUDNN_WORKSPACE_MB=${INFINITRAIN_CUDNN_WORKSPACE_MB:-1024}
export INFINITRAIN_CUDNN_BN=${INFINITRAIN_CUDNN_BN:-3}
nvidia-smi > "$dest/hardware.txt"
native() {
  for model in resnet18 mobilenetv2; do
    "$bin" --mode=benchmark --device=cuda --conv_backend=cudnn --model="$model" \
      --bench_batch_sizes=32,64,128,256 --warmup_iters=5 --bench_iters=20 --seed=2026 \
      > "$dest/${model}_$1.log" 2>&1
    test "$(grep -c '\[BENCHMARK\]' "$dest/${model}_$1.log")" = 4
  done
}
reference() {
  python3 scripts/pytorch_ref/benchmark_pytorch_cifar10.py --device cuda --benchmark-only \
    --seed 2026 --cpu-threads 2 --models resnet18 mobilenetv2 --batch-sweep 32 64 128 256 \
    --warmup-steps 5 --measure-steps 20 --json-out "$dest/torch_$1.json" > "$dest/torch_$1.log" 2>&1
}
for round in 1 2 3; do
  echo "ROUND $round $(date -u +%T)"
  if [[ "$round" = 2 ]]; then
    reference "$round"
    native "$round"
  else
    native "$round"
    reference "$round"
  fi
done
echo BENCH_COMPLETE
