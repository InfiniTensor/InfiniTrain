#!/usr/bin/env bash
# Paired full-length confirmation, separate from the main competition table.
set -euo pipefail
train=${1:?Original B128 train directory}
out=${2:?New output directory}
bin=${CIFAR_GPU_BUILD_DIR:-build/cuda}/cifar10
driver=example/cifar10/scripts/train_precision.py
test -s "$train/result.json" && test -x "$bin" && test -s "$driver" || exit 2
mkdir "$out"
out=$(cd "$out" && pwd)
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export NVIDIA_TF32_OVERRIDE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 NCCL_DEBUG=WARN
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MKL_DYNAMIC=FALSE VECLIB_MAXIMUM_THREADS=1
sha256sum "$bin" "$driver" "$0" "$train/result.json" "$train"/tuning/*.bin > "$out/inputs.sha256"
for trial in 1 2 3; do
 for model in resnet18 mobilenetv2; do
  for amp in bf16 fp16; do
   name="$model-$amp"
   order='ref test'
   if [[ "$amp" = fp16 && "$trial" != 2 || "$amp" = bf16 && "$trial" = 2 ]]; then order='test ref'; fi
   for variant in $order; do
    key="$name-$trial-$variant"
    bucket=4
    ctas=8
    if [[ "$variant" = test ]]; then
     if [[ "$model" = resnet18 ]]; then bucket=8; else bucket=1; ctas=4; fi
    fi
    d="$out/$key"; p="$d/$name"
    mkdir "$d"
    export NCCL_MIN_CTAS=$ctas NCCL_MAX_CTAS=$ctas NCCL_DEBUG_FILE="$d/nccl.%p.log"
    echo "$key $bucket $ctas" | tee -a "$out/order.txt"
    cfg=(--device=cuda --data="$PWD/data/cifar-10-batches-bin" --world=2 --cuda_graph=true
      --model="$model" --batch=128 --epochs=20 --amp="$amp" --seed=42 --lr=0.1
      --momentum=0.9 --weight_decay=0.0005 --ddp_bucket_mib="$bucket")
    start=$(date +%s.%N)
    timeout -k 15 160 "$bin" "${cfg[@]}" --mode=train --checkpoint="$p.ckpt" --indices="$p" \
      --cuda_tuning="$train/tuning/$name.bin" >"$p.jsonl" 2>"$p.stderr"
    echo "$start $(date +%s.%N)" > "$p.clock"
    timeout -k 15 90 "$bin" "${cfg[@]}" --mode=eval --resume="$p.ckpt" >"$p.reload.jsonl" 2>>"$p.stderr"
    python3 -B "$driver" --binary "$bin" --device cuda --threads 1 --world 2 --check-only \
      --reuse-tuning "$train/tuning" --directory "$d" --compare-directory "$train/logs" \
      --models "$model" --precisions "$amp" --seed 42 --output "$d/result.json"
   done
  done
 done
done
date -u
echo 'exit=0'
