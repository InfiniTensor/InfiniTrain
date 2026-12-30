#!/usr/bin/env bash
# Supplementary weak scaling only. The competition baseline remains global B128.
set -euo pipefail
out=${1:?new directory for supplementary results}
mkdir -p "$(dirname "$out")"
mkdir "$out"
binary=${CIFAR_GPU_BUILD_DIR:-build/cuda}/cifar10
export NCCL_DEBUG=WARN NCCL_DEBUG_FILE="$(cd "$out" && pwd)/nccl.%p.log"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NVIDIA_TF32_OVERRIDE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export NCCL_MIN_CTAS=8 NCCL_MAX_CTAS=8
ref=example/cifar10/scripts/torch_reference.py
date -u > "$out/environment.log"
sha256sum "$binary" "$ref" example/cifar10/scripts/train_precision.py >> "$out/environment.log"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv >> "$out/environment.log"
printf 'NCCL_MIN_CTAS=%s NCCL_MAX_CTAS=%s\n' "$NCCL_MIN_CTAS" "$NCCL_MAX_CTAS" >> "$out/environment.log"
python3 - --binary "$binary" --world 2 --seed 42 --threads 1 --directory "$out/logs" --output "$out/result.json" <<'PY'
import math, sys
sys.path.insert(0, 'example/cifar10/scripts')
import train_precision as runner
# The original driver pins B=128 for baseline runs. Only this process changes
# the global batch and the implied number of steps, including index auditing.
runner.BATCH = 256
runner.STEPS = math.ceil(runner.SAMPLES / runner.BATCH)
runner.main()
PY
for model in resnet18 mobilenetv2;do
  "$binary" --mode=init --device=cuda --model="$model" --seed=42 --output="$out/$model.bin"
done
sha256sum "$out"/{resnet18,mobilenetv2}.bin > "$out/weights.sha256"
for amp in fp32 bf16 fp16;do
 for model in resnet18 mobilenetv2;do
  timeout -k 15 300 python3 -m torch.distributed.run --rdzv-backend=c10d \
    --local-addr=127.0.0.1 --rdzv-endpoint=127.0.0.1:0 --nnodes=1 --nproc-per-node=2 \
    "$ref" train --threads 1 --model "$model" --amp "$amp" --device cuda \
    --weights "$out/$model.bin" --batch 256 --seed 42 --cuda-graph --warmup 12 \
    --epochs 20 --lr 0.1 --momentum 0.9 --weight-decay 0.0005 > "$out/torch-$model-$amp.jsonl"
  tail -1 "$out/torch-$model-$amp.jsonl"
 done
done
date -u >> "$out/environment.log"
echo 'exit=0'
