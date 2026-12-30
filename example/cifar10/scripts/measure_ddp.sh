#!/usr/bin/env bash
# Run from a configured two-GPU machine after gpu.sh build and gpu.sh data.
# Each phase writes new files. Reuse the same run ID for the replay phase.
set -euo pipefail
cd "$(dirname "$0")/../../.."
phase=${1:?phase required: verify, train, replay, single, pytorch, benchmark}
id=${2:?choose a run ID}
if [[ ! "$id" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
  echo "Invalid run ID" >&2
  exit 2
fi
gpu=example/cifar10/gpu.sh
binary=${CIFAR_GPU_BUILD_DIR:-build/cuda}/cifar10
python_bin=${PYTHON:-python3}
test -x "$binary"
test -r data/cifar-10-batches-bin/test_batch.bin
run=example/cifar10/weights/local/"$id"
out="$run/$phase"
case "$phase" in
  verify|train|single|pytorch|benchmark) ;;
  replay) test -d "$run/train/tuning" && test -f "$run/train/result.json" || {
    echo "Finish train for this ID first" >&2
    exit 2
  };;
  *) echo "Unknown phase: $phase" >&2; exit 2;;
esac
mkdir -p "$run"
mkdir "$out"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NVIDIA_TF32_OVERRIDE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 NCCL_DEBUG=WARN
export NCCL_DEBUG_FILE="$PWD/$out/nccl.%p.log"
{
  date -u
  sha256sum "$binary" example/cifar10/scripts/{measure_ddp.sh,train_precision.py,torch_reference.py,benchmark_cpu.py}
  printf 'CUDA_VISIBLE_DEVICES=%s NCCL_MIN_CTAS=%s NCCL_MAX_CTAS=%s\n' \
    "${CUDA_VISIBLE_DEVICES:-all}" "${NCCL_MIN_CTAS:-auto}" "${NCCL_MAX_CTAS:-auto}"
  nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
  nvidia-smi topo -m
  "$python_bin" -c 'import torch; print("torch",torch.__version__,"CUDA",torch.version.cuda,"cuDNN",torch.backends.cudnn.version(),"NCCL",torch.cuda.nccl.version()); assert torch.cuda.device_count() >= 2'
} > "$out/environment.log"
case "$phase" in
  verify)
    "$gpu" regression -j1 > "$out/ctest.log"
    "$gpu" verify-overflow > "$out/overflow.log"
    "$gpu" verify --threads 1 --full --extra-batches 16 32 64 80 256 --output "$out/verify.json"
    for world in 1 2; do
      "$gpu" verify-resume --world "$world" --output "$out/resume$world.json"
    done
    ;;
  train|single|replay)
    opts=(--world 2)
    case "$phase" in
      single) opts=(--world 1);;
      train) opts+=(--save-tuning "$out/tuning");;
      replay) opts+=(--reuse-tuning "$run/train/tuning" --compare-directory "$run/train/logs");;
    esac
    "$gpu" train-precision "${opts[@]}" --threads 1 --seed 42 \
      --directory "$out/logs" --output "$out/result.json"
    ;;
  pytorch)
    for model in resnet18 mobilenetv2; do
      "$gpu" init --model="$model" --seed=42 --output="$out/$model.bin"
    done
    for amp in fp32 bf16 fp16; do
      for model in resnet18 mobilenetv2; do
        "$python_bin" -m torch.distributed.run --rdzv-backend=c10d \
          --local-addr=127.0.0.1 --rdzv-endpoint=127.0.0.1:0 --nnodes=1 --nproc-per-node=2 \
          example/cifar10/scripts/torch_reference.py train --device cuda --model "$model" \
          --weights "$out/$model.bin" --amp "$amp" --batch 128 --seed 42 --threads 1 \
          --cuda-graph --warmup 12 --epochs 20 --lr 0.1 --momentum 0.9 --weight-decay 0.0005 \
          > "$out/torch-$model-$amp.jsonl"
      done
    done
    ;;
  benchmark)
    for trial in 1 2 3; do
      order=()
      if ((trial % 2 == 0)); then order+=(--pytorch-first); fi
      for amp in fp32 bf16 fp16; do
        "$gpu" benchmark --threads 1 --execution graph --amp "$amp" --warmup 12 --steps 100 \
          --batches 32 64 128 256 --pair-batch 128 "${order[@]}" \
          --output "$out/bench-$amp-$trial-graph.json"
      done
    done
    ;;
esac
date -u >> "$out/environment.log"
printf 'Finished %s in %s\n' "$phase" "$out"
