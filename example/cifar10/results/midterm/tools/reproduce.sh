#!/usr/bin/env bash
# Run from a configured InfiniTrain tree. All task outputs are local.
set -euo pipefail
tools=$(cd "$(dirname "$0")" && pwd)
phase=${1:?phase required}
run=${2:?new run name required}
[[ "$run" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || exit 2
base=example/cifar10
cpu=$base/cpu.sh
gpu=$base/gpu.sh
scripts=$base/scripts
cpu_dir=${CIFAR_BUILD_DIR:-build/cpu}
gpu_dir=${CIFAR_GPU_BUILD_DIR:-build/cuda}
root=$base/weights/local/"$run"
test -x "$gpu" && test -x "$cpu" && test -r data/cifar-10-batches-bin/test_batch.bin || {
  echo 'Run from the InfiniTrain root after preparing the dataset' >&2
  exit 1
}
export PYTHON=python3 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export NCCL_MIN_CTAS=8 NCCL_MAX_CTAS=8 NCCL_DEBUG=WARN
export NVIDIA_TF32_OVERRIDE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset TORCH_CUDNN_V8_API_DISABLED DISABLE_ADDMM_CUDA_LT
if [[ "$phase" == single-reference ]]; then
  for model in resnet18 mobilenetv2; do
    test -s "$root/pytorch/$model.bin" || {
      echo "Run the pytorch phase for run '$run' first. Missing $root/pytorch/$model.bin" >&2
      exit 2
    }
  done
fi
mkdir -p "$root"
out="$root/$phase"
case "$phase" in
  verify|train|single|replay|benchmark|pytorch)
    exec bash "$scripts/measure_ddp.sh" "$phase" "$run";;
  cpu|cpu-benchmark|export|single-reference|diagnostics|regression)
    mkdir "$out";;
  lifecycle) exec bash "$tools/lifecycle.sh" "$out";;
  weak) exec bash "$tools/weak_scaling.sh" "$out";;
  prepare|ab|scan|trace)
    args=(--inputs "$root/controlled/inputs" --tuning "$root/controlled/tuning" --training "$root/train")
    python3 "$tools/bench_ddp.py" "$phase" "${args[@]}" --output "$out"
    if [[ "$phase" = trace ]]; then
      python3 "$tools/profile_intervals.py" "$out"/*.sqlite
    fi
    exit 0;;
  *) echo "Unknown phase $phase" >&2; exit 2;;
esac
case "$phase" in
  cpu)
    "$cpu" regression -j1 > "$out/ctest.log"
    "$cpu" verify-overflow > "$out/overflow.log"
    "$cpu" verify --full --extra-batches 16 32 64 80 256 --threads 1 --output "$out/validation-m5.json"
    for m in resnet18 mobilenetv2; do
      "$cpu" train-precision --models "$m" --threads 1 --seed 42 --directory "$out/$m" --output "$out/$m.json"
    done;;
  cpu-benchmark)
    for trial in 1 2 3; do
      swap=(--threads 1)
      if [[ "$trial" = 2 ]]; then swap+=(--pytorch-first); fi
      "$cpu" benchmark --warmup 3 --steps 8 --batches 32 64 128 256 \
        --pair-batch 0 "${swap[@]}" --output "$out/b$trial.json"
    done;;
  export)
    python3 "$tools/export_layers.py" --repo . --binary "$cpu_dir/cifar10" --output "$out/tables"
    python3 "$scripts/export_fixture.py" --device cpu --binary "$cpu_dir/cifar10" \
      --full-weights "$out/native" --fixtures "$out/compact"
    for m in resnet18 mobilenetv2; do
      "$cpu" torch export --model "$m" --weights "$out/native/$m.bin" --output "$out/export-$m.bin" --threads 1
      "$cpu" probe --model="$m" --weights="$out/export-$m.bin" --input="$out/compact/batch.bin" \
        --batch=1 --steps=1 --output="$out/check-$m.bin"
    done;;
  single-reference)
    mkdir "$out/initial"
    for m in resnet18 mobilenetv2; do
      "$gpu_dir/cifar10" --mode=init --model="$m" --seed=42 --output="$out/initial/$m.bin"
    done
    python3 "$tools/compare_init.py" "$out/initial" "$root/pytorch" "$out/initial-fields.json"
    for a in fp32 bf16 fp16; do
      for m in resnet18 mobilenetv2; do
        "$gpu" torch train --model "$m" --amp "$a" --weights "$out/initial/$m.bin" --batch 128 \
          --threads 1 --seed 42 --cuda-graph --warmup 12 --epochs 20 \
          --lr 0.1 --momentum 0.9 --weight-decay 0.0005 > "$out/torch-$m-$a.jsonl"
      done
    done;;
  diagnostics)
    # Tolerance failures are the quantity under study. Require complete reports.
    for kind in default v7 noLt pinned; do
      unset TORCH_CUDNN_V8_API_DISABLED DISABLE_ADDMM_CUDA_LT
      opts=(--model resnet18 --extra-batches 128)
      case "$kind" in
        default) opts=(--full);;
        v7) export TORCH_CUDNN_V8_API_DISABLED=1;;
        noLt) export DISABLE_ADDMM_CUDA_LT=1;;
        pinned) export TORCH_CUDNN_V8_API_DISABLED=1 DISABLE_ADDMM_CUDA_LT=1;;
      esac
      status=0
      p="$out/alignment-$kind"
      python3 "$scripts/verify_cpu.py" --device cuda --binary "$gpu_dir/cifar10" --suite models \
        "${opts[@]}" --threads 1 --output "$p.json" > "$p.log" 2>&1 || status=$?
      echo "exit=$status" >> "$p.log"
      python3 - "$p.json" "$kind" "$status" <<'PY'
import json,sys
q=json.load(open(sys.argv[1]))
count=4008 if sys.argv[2]=='default' else 380
if len(q['metrics'])!=count or int(sys.argv[3])!=int(bool(q['failed'])):
    raise ValueError('incomplete diagnostic')
print(sys.argv[2],len(q['failed']),'out of',count)
PY
    done
    unset TORCH_CUDNN_V8_API_DISABLED DISABLE_ADDMM_CUDA_LT
    python3 "$tools/diagnose_gates.py" --binary "$gpu_dir/cifar10" --output "$out/gates.json";;
  regression)
    ctest --test-dir "$gpu_dir" -j1 --output-on-failure > "$out/all.log"
    rt=$(find "$gpu_dir" -name test_cifar_runtime_cuda -type f -print -quit)
    test -x "$rt"
    compute-sanitizer --tool memcheck --error-exitcode 83 "$rt" > "$out/memcheck.log" 2>&1;;
esac
