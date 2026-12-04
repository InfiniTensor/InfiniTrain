#!/usr/bin/env bash
# Read-only inputs: a CUDA-enabled build and the independent PyTorch oracle.
set -euo pipefail
if [ "$#" -ne 2 ]; then
  echo "usage: $0 BUILD_DIR NEW_RESULTS_DIR" >&2
  exit 2
fi
build="$1"
out="$2"
here="$(cd "$(dirname "$0")" && pwd)"
test -x "$build/cifar10_resnet18_smoke"
mkdir "$out"
export OMP_NUM_THREADS=1
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | tee "$out/device.txt"
for arch in resnet18 mobilenetv2; do
  CUDA_VISIBLE_DEVICES=0 "$build/cifar10_resnet18_smoke" "$out/$arch" "$arch" cuda \
    2>&1 | tee "$out/$arch-smoke.log"
  python3 "$here/verify_resnet18_step.py" "$out/$arch" --arch "$arch" \
    2>&1 | tee "$out/$arch-pytorch.log"
done
