#!/usr/bin/env bash
# Run from the InfiniTrain root after the CUDA build. Keep per-stage exit codes.
set -eu
export NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 GLOG_logtostderr=1
dest=${1:?provide a new report directory}
mkdir -p "$(dirname "$dest")"
mkdir "$dest"
w=example/cifar10/weights
ref=scripts/pytorch_ref
bin=${CIFAR10_BIN:-./build/cifar10}
test -x "$bin"
failed=0
run() {
  local name=$1 code=0
  shift
  printf '%q ' "$@" > "$dest/$name.cmd"
  printf '\n' >> "$dest/$name.cmd"
  echo "START $name $(date -u +%T)"
  "$@" > "$dest/$name.log" 2>&1 || code=$?
  printf '%s\t%s\n' "$name" "$code" >> "$dest/status.tsv"
  echo "END $name $code $(date -u +%T)"
  if [ "$code" != 0 ]; then failed=1; tail -n 2 "$dest/$name.log"; fi
}
nvidia-smi > "$dest/hardware.txt"
python3 -c 'import torch; print(torch.__version__, torch.version.cuda,torch.backends.cudnn.version())' >> "$dest/hardware.txt"
run generate_ops python3 "$ref/gen_op_goldens.py" --seed 2026 --out-dir "$w/goldens_ops"
for backend in cudnn custom im2col; do
  run "ops_$backend" "$bin" --mode=align --align_kind=ops --device=cuda --conv_backend="$backend" --goldens_dir="$w/goldens_ops" --actuals_dir="$w/cuda_$backend/ops"
  run "diff_$backend" python3 "$ref/verify_alignment.py" --mode op --device cuda --ref "$w/goldens_ops" --actual "$w/cuda_$backend/ops" --report-out "$dest/ops_$backend.md" --json-out "$dest/ops_$backend.json"
done
for model in resnet18 mobilenetv2; do
  run "bench_$model" "$bin" --mode=benchmark --device=cuda --conv_backend=cudnn --model="$model" --bench_batch_sizes=32,64,128,256 --warmup_iters=5 --bench_iters=20 --seed=2026
  run "ckpt_$model" "$bin" --mode=verify_ckpt --device=cuda --conv_backend=cudnn --model="$model" --ckpt_dir="$w/ckpt_cuda_$(basename "$dest")/$model" --seed=2026
done
run torch_bench python3 "$ref/benchmark_pytorch_cifar10.py" --device cuda --benchmark-only --models resnet18 mobilenetv2 --batch-sweep 32 64 128 256 --warmup-steps 5 --measure-steps 20 --json-out "$dest/torch_bench.json"
echo "FINISHED $failed"
exit "$failed"
