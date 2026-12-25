#!/usr/bin/env bash
# Run in a fresh report directory on one otherwise idle GPU.
set -euo pipefail
export NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 GLOG_logtostderr=1
dest=${1:?provide a new output directory}
bin=${CIFAR10_BIN:-./build/cifar10}
test -x "$bin"
mkdir -p "$(dirname "$dest")"
mkdir "$dest"
nvidia-smi > "$dest/hardware.txt"
unset INFINITRAIN_ALLOW_TF32
export INFINITRAIN_DETERMINISTIC=1
measure() {
  local backend=$1 model=$2 bn=$3 limit=$4 batch=$5 label=$6
  echo "BENCH $label $(date -u +%T)"
  INFINITRAIN_CUDNN_WORKSPACE_MB="$limit" INFINITRAIN_CUDNN_BN="$bn" \
    "$bin" --mode=benchmark --device=cuda --conv_backend="$backend" --model="$model" \
    --bench_batch_sizes="$batch" --warmup_iters=5 --bench_iters=20 --seed=2026 > "$dest/$label.log" 2>&1
  tail -n 1 "$dest/$label.log"
}
for model in resnet18 mobilenetv2; do
  measure cudnn "$model" 0 64 32,64,128,256 "${model}_base"
  measure cudnn "$model" 1 64 32,64,128,256 "${model}_bn"
done
for round in 1 2 3; do
  limits="64 256 512"
  if [ "$round" = 2 ]; then limits="256 512 64"; fi
  if [ "$round" = 3 ]; then limits="512 64 256"; fi
  for limit in $limits; do
    measure cudnn resnet18 0 "$limit" 256 "resnet18_ws${limit}_r$round"
  done
done
for model in resnet18 mobilenetv2; do
  measure custom "$model" 0 64 32,64,128,256 "${model}_custom"
done
python3 scripts/pytorch_ref/benchmark_pytorch_cifar10.py --device cuda --benchmark-only --seed 2026 \
  --cpu-threads 2 --models resnet18 mobilenetv2 --batch-sweep 32 64 128 256 \
  --warmup-steps 5 --measure-steps 20 --json-out "$dest/torch_bench.json" > "$dest/torch.log" 2>&1
echo BENCH_COMPLETE
