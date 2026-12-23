#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
out=${1:?usage: capture_timeline.sh NEW_DIRECTORY [resnet18|mobilenetv2] [world] [warmup] [steps] [global_batch]}
model=${2:-resnet18}
world=${3:-2}
warmup=${4:-10}
steps=${5:-3}
batch=${6:-128}
[[ "$model" == resnet18 || "$model" == mobilenetv2 ]]
[[ "$world" == 1 || "$world" == 2 ]]
[[ "$warmup" =~ ^[0-9]+$ && "$steps" =~ ^[1-9][0-9]*$ && "$batch" =~ ^[1-9][0-9]*$ ]]
command -v nsys >/dev/null
build_dir=${CIFAR_PROFILE_BUILD_DIR:-build/cuda-profile}
mkdir -p "$(dirname "$out")"
mkdir "$out"
CIFAR_GPU_BUILD_DIR="$build_dir" CIFAR_PROFILE_NVTX=ON ./example/cifar10/gpu.sh build --target cifar10 >"$out/build.log" 2>&1
export NCCL_DEBUG=WARN NVIDIA_TF32_OVERRIDE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
nsys --version >"$out/capture.log"
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx \
  --cuda-graph-trace=node --trace-fork-before-exec=true --output="$out/cupti" \
  "$build_dir/cifar10" --mode=train --device=cuda --model="$model" --world="$world" \
  --batch="$batch" --stop_after="$((warmup + steps))" --epochs=20 >>"$out/capture.log" 2>&1
nsys export --type=sqlite --output="$out/cupti.sqlite" "$out/cupti.nsys-rep" >>"$out/capture.log" 2>&1
echo "Captured $model, $world rank(s), global batch $batch; measured steps $((warmup+1))..$((warmup+steps)) in $out"
