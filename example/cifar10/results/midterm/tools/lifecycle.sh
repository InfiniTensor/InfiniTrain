#!/usr/bin/env bash
# Run from the InfiniTrain root after the data and environment are ready.
set -euo pipefail
out=${1:?new log directory}
mkdir "$out"
export NCCL_DEBUG=WARN NCCL_DEBUG_FILE="$(cd "$out" && pwd)/nccl.%p.log"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NVIDIA_TF32_OVERRIDE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export NCCL_MIN_CTAS=8 NCCL_MAX_CTAS=8
ref=example/cifar10/scripts/torch_reference.py
checksum=(sha256sum)
if ! command -v sha256sum >/dev/null 2>&1; then checksum=(shasum -a 256); fi
"${checksum[@]}" "$ref" > "$out/lifecycle.sha256"
for case_name in benchmark normal overflow; do
  args=(train --train-limit 336 --test-limit 256 --epochs 2 --batch 128)
  if [[ $case_name == benchmark ]]; then
    args=(benchmark --steps 100 --batch 64)
  elif [[ $case_name == overflow ]];then
    args+=(--lr 1e20)
  fi
  p="$out/$case_name.log"
  date -u > "$p"
  rc=0
  timeout -k 10 90 python3 -m torch.distributed.run --rdzv-backend=c10d \
      --local-addr=127.0.0.1 --rdzv-endpoint=127.0.0.1:0 --nnodes=1 --nproc-per-node=2 \
      "$ref" "${args[@]}" --threads=1 --model=resnet18 --amp=fp32 --device=cuda \
      --warmup=12 --cuda-graph >> "$p" 2>&1 || rc=$?
  echo "exit=$rc" >> "$p"
  date -u >> "$p"
  echo "$case_name $rc"
  if [[ $case_name == overflow ]]; then
    test "$rc" = 1
  else
    test "$rc" = 0
  fi
done
python3 -B "$(dirname "$0")/check_lifecycle.py" "$out"
