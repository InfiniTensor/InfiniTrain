#!/usr/bin/env bash
set -euo pipefail

# 用法：bash tests/vision/run_acceptance.sh PHASE DEVICE BUILD DATA OUTPUT
# PHASE: parity | smoke | benchmark | train20 | ddp
# 输出目录须为新路径。parity 和 benchmark 不读取 DATA，可传 '-'。
if [[ $# != 5 ]]; then
  echo 'Usage: run_acceptance.sh {parity|smoke|benchmark|train20|ddp} {cpu|cuda} BUILD DATA OUTPUT' >&2
  exit 2
fi
phase=$1
backend=$2
build=$(realpath -e -- "$3")
data=$4
out=$(realpath -m -- "$5")
repo=$(cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$repo"
if [[ "$backend" != cpu && "$backend" != cuda ]]; then
  echo 'DEVICE must be cpu or cuda' >&2
  exit 2
fi
if [[ "$phase" == ddp && "$backend" != cuda ]]; then
  echo 'The DDP phase requires two CUDA devices and a NCCL build' >&2
  exit 2
fi
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
git rev-parse HEAD > "$out/base-commit.txt"
git status --short --branch > "$out/worktree-status.txt"
sha256sum "$build/cifar10" "$build/cifar10_probe" "$build/infini_run" > "$out/binaries.sha256"

py=${PYTHON:-python3}
threads=${OMP_NUM_THREADS:-2}
export OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads
export PYTHONDONTWRITEBYTECODE=1
v=example/cifar10/validate.py
check=tests/vision/verify_run.py
status=0

run() {
  local name=$1
  shift
  local rc=0
  printf '%q ' "$@" > "$out/$name.command"
  printf '\n' >> "$out/$name.command"
  if ! sha256sum --check --status "$out/binaries.sha256"; then
    printf 'Executable changed since phase start\n' > "$out/$name.log"
    printf '%s\t%s\n' "$name" 1 | tee -a "$out/exits.tsv"
    status=1
    return 1
  fi
  "$@" > "$out/$name.log" 2>&1 || rc=$?
  if ! sha256sum --check --status "$out/binaries.sha256"; then
    printf 'Executable changed during command\n' >> "$out/$name.log"
    rc=1
  fi
  printf '%s\t%s\n' "$name" "$rc" | tee -a "$out/exits.tsv"
  if (( rc != 0 )); then
    status=1
  fi
  return "$rc"
}

runtime=(--device="$backend")
models=(resnet18 mobilenet_v2)
case "$phase" in
parity)
  for model in "${models[@]}"; do
    for spec in '1 64 eval 1' '8 32 train 3' '128 32 train 1'; do
      read -r batch size mode steps <<< "$spec"
      id="$model-b$batch-s$size"
      fixture="$out/fixtures/$id"
      run "inputs-$id" "$py" "$v" generate "$fixture" --model="$model" \
        --batch-size="$batch" --image-size="$size" --batches="$steps" \
        --seed=42 --nontrivial-bn || continue
      run "torch-$id" "$py" "$v" reference "$fixture" --model="$model" \
        "${runtime[@]}" --mode="$mode" --threads="$threads" --steps="$steps" \
        --output="$out/torch/$id" || continue
      run "infini-$id" "$build/cifar10_probe" --model="$model" "${runtime[@]}" \
        --weights="$fixture/weights.bin" --inputs="$fixture/inputs.bin" \
        --mode="$mode" --steps="$steps" --output="$out/infini/$id" || continue
      run "compare-$id" "$py" "$v" compare --actual="$out/infini/$id/rank_0" \
        --reference="$out/torch/$id" "${runtime[@]}" --steps="$steps" \
        --report="$out/compare-$id.json" || continue
    done
  done
  ;;
smoke | ddp)
  data=$(realpath -e -- "$data")
  ranks=1
  launcher=()
  if [[ "$phase" == ddp ]]; then
    ranks=2
    models=(resnet18)
    launcher=("$build/infini_run" --nnodes=1 --nproc_per_node=2)
    fixture="$out/fixtures/ddp-b8-s32"
    if run inputs-ddp "$py" "$v" generate "$fixture" --model=resnet18 \
         --batch-size=8 --seed=42 --nontrivial-bn; then
      probe=("$build/cifar10_probe" --device=cuda --model=resnet18 --mode=frozen \
             --weights="$fixture/weights.bin" --inputs="$fixture/inputs.bin")
      if run ddp-grad-single "${probe[@]}" --output="$out/grad-single" &&
         run ddp-grad-double "${launcher[@]}" "${probe[@]}" --output="$out/grad-double"; then
        if ! run ddp-grad-compare "$py" "$v" compare-ddp \
            --single="$out/grad-single" --distributed="$out/grad-double" \
            --world-size=2 --report="$out/ddp-grad.json"; then
          status=1
        fi
      fi
    fi
    if run ddp-full-epoch "${launcher[@]}" "$build/cifar10" --device=cuda \
        --model=resnet18 --dataset="$data" --epochs=1 --batch_size=128 \
        --log_every=50 --shard_log_dir="$out/full-shards"; then
      if ! run ddp-full-shards "$py" "$check" shards "$out/full-shards" \
           --world-size=2 --samples=50000; then
        status=1
      fi
    fi
  fi
  for model in "${models[@]}"; do
    dest="$out/$model"
    train=("${launcher[@]}" "$build/cifar10" "${runtime[@]}" --dataset="$data" \
           --model="$model" --epochs=2 --batch_size=8 --train_samples=32 \
           --test_samples=32 --log_every=1)
    run "$model-full" "${train[@]}" --checkpoint_dir="$dest/full" \
      --shard_log_dir="$dest/shards" || continue
    run "$model-shards" "$py" "$check" shards "$dest/shards" \
      --world-size="$ranks" --samples=32 || continue
    run "$model-stop" "${train[@]}" --checkpoint_dir="$dest/split" \
      --stop_after_step=2 || continue
    run "$model-resume" "${train[@]}" --checkpoint_dir="$dest/split" \
      --resume="$dest/split/step_2" || continue
    run "$model-recovery" "$py" "$check" recovery --world-size="$ranks" \
      --full-log="$out/$model-full.log" --interrupted-log="$out/$model-stop.log" \
      --resumed-log="$out/$model-resume.log" --full-checkpoint="$dest/full/step_8" \
      --resumed-checkpoint="$dest/split/step_8" --split-step=2 --final-step=8 || continue
  done
  ;;
benchmark)
  for model in "${models[@]}"; do
    for batch in 32 64 128 256; do
      id="$model-b$batch"
      fixture="$out/fixtures/$id"
      run "inputs-$id" "$py" "$v" generate "$fixture" --model="$model" \
        --batch-size="$batch" --seed=42 || continue
      run "torch-$id" "$py" "$v" reference "$fixture" --model="$model" \
        "${runtime[@]}" --mode=train --threads="$threads" --benchmark \
        --warmup=3 --steps=10 || continue
      probe=("$build/cifar10_probe" --model="$model" "${runtime[@]}" --mode=train \
             --weights="$fixture/weights.bin" --inputs="$fixture/inputs.bin" \
             --benchmark --warmup=3 --steps=10)
      run "infini-$id" "${probe[@]}" || continue
      if [[ "$backend" == cuda && "$model" == resnet18 && "$batch" == 128 ]]; then
        run "ddp-$id" "$build/infini_run" --nnodes=1 --nproc_per_node=2 "${probe[@]}" || continue
      fi
    done
  done
  ;;
train20)
  data=$(realpath -e -- "$data")
  for model in "${models[@]}"; do
    run "$model-train20" "$build/cifar10" "${runtime[@]}" --dataset="$data" \
      --model="$model" --epochs=20 --batch_size=128 --checkpoint_dir="$out/$model" || continue
    run "$model-accuracy" "$py" "$check" accuracy "$out/$model-train20.log" \
      --model="$model" || continue
  done
  ;;
*)
  echo "Unknown phase: $phase" >&2
  exit 2
  ;;
esac
exit "$status"
