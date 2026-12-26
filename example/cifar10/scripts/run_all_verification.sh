#!/usr/bin/env bash
set -euo pipefail

# End-to-end verification & benchmark script for RTX 5090 (single & 2-GPU DDP).
# Usage: bash example/cifar10/scripts/run_all_verification.sh /path/to/cifar-10-batches-bin

CIFAR_DIR="${1:-/data/cifar-10-batches-bin}"
BUILD_DIR="${BUILD_DIR:-build-cuda}"
CUDA_ARCH="${CUDA_ARCH:-120}"
OUT_ROOT="${OUT_ROOT:-./verification_outputs}"
mkdir -p "${OUT_ROOT}"

echo "=== [1/6] Configure & Build (CUDA arch=${CUDA_ARCH}, cuDNN auto) ==="
cmake -S . -B "${BUILD_DIR}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=ON -DUSE_CUDNN=ON -DUSE_NCCL=ON -DBUILD_TEST=ON \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}"
cmake --build "${BUILD_DIR}" -j

echo "=== [2/6] Run Unit Tests (CPU + CUDA) ==="
ctest --test-dir "${BUILD_DIR}" --output-on-failure

echo "=== [3/6] PyTorch Numerical Alignment Matrix (CPU & CUDA) ==="
for dev in cpu cuda; do
  for model in resnet18 mobilenetv2; do
    for bs in 1 8; do
      for res in 32 64; do
        case_dir="${OUT_ROOT}/align/${model}_${dev}_bs${bs}_r${res}"
        python3 example/cifar10/scripts/align_verify.py export \
          --model "${model}" --device "${dev}" --batch_size "${bs}" \
          --resolution "${res}" --steps 5 --out_dir "${case_dir}/ref"
        "./${BUILD_DIR}/cifar10" --model="${model}" --device="${dev}" \
          --align_steps=5 --align_ref_dir="${case_dir}/ref" \
          --align_out_dir="${case_dir}/it"
        echo "--- Compare: ${model} ${dev} bs=${bs} res=${res} ---"
        python3 example/cifar10/scripts/align_verify.py compare \
          --ref_dir "${case_dir}/ref" --infinitrain_dir "${case_dir}/it" \
          --device "${dev}"
      done
    done
  done
  # Eval mode check + bs=128 CUDA check
  eval_dir="${OUT_ROOT}/align/resnet18_${dev}_eval"
  python3 example/cifar10/scripts/align_verify.py export \
    --model resnet18 --device "${dev}" --batch_size 8 --resolution 32 \
    --steps 1 --eval_mode --out_dir "${eval_dir}/ref"
  "./${BUILD_DIR}/cifar10" --model=resnet18 --device="${dev}" \
    --align_steps=1 --eval_mode --align_ref_dir="${eval_dir}/ref" \
    --align_out_dir="${eval_dir}/it"
  python3 example/cifar10/scripts/align_verify.py compare \
    --ref_dir "${eval_dir}/ref" --infinitrain_dir "${eval_dir}/it" \
    --device "${dev}"
done

# Batch size 128 alignment on CUDA
bs128_dir="${OUT_ROOT}/align/resnet18_cuda_bs128"
python3 example/cifar10/scripts/align_verify.py export \
  --model resnet18 --device cuda --batch_size 128 --resolution 32 \
  --steps 5 --out_dir "${bs128_dir}/ref"
"./${BUILD_DIR}/cifar10" --model=resnet18 --device=cuda --align_steps=5 \
  --align_ref_dir="${bs128_dir}/ref" --align_out_dir="${bs128_dir}/it"
python3 example/cifar10/scripts/align_verify.py compare \
  --ref_dir "${bs128_dir}/ref" --infinitrain_dir "${bs128_dir}/it" --device cuda

echo "=== [4/6] Throughput & Memory Benchmarks (InfiniTrain vs PyTorch) ==="
for bs in 32 64 128 256; do
  for backend in cudnn im2col; do
    "./${BUILD_DIR}/cifar10" --model=resnet18 --device=cuda \
      --conv_backend="${backend}" --batch_size="${bs}" \
      --benchmark_only --warmup_steps=10 --bench_steps=50
  done
  python3 example/cifar10/scripts/benchmark_pytorch.py \
    --model resnet18 --device cuda --batch_size "${bs}" --warmup 10 --steps 50
done

# Naive baseline ablation & MobileNetV2 + BF16 comparison
"./${BUILD_DIR}/cifar10" --model=resnet18 --device=cuda --conv_backend=naive \
  --batch_size=128 --benchmark_only --warmup_steps=3 --bench_steps=10
"./${BUILD_DIR}/cifar10" --model=resnet18 --device=cuda --dtype=bfloat16 \
  --batch_size=128 --benchmark_only --warmup_steps=10 --bench_steps=50
"./${BUILD_DIR}/cifar10" --model=mobilenetv2 --device=cuda --conv_backend=cudnn \
  --batch_size=128 --benchmark_only --warmup_steps=10 --bench_steps=50
python3 example/cifar10/scripts/benchmark_pytorch.py \
  --model mobilenetv2 --device cuda --batch_size 128 --warmup 10 --steps 50

echo "=== [5/6] 20-Epoch End-to-End Training & Checkpoint Resume ==="
if [ -d "${CIFAR_DIR}" ]; then
  "./${BUILD_DIR}/cifar10" --dataset="${CIFAR_DIR}" --model=resnet18 \
    --device=cuda --batch_size=128 --epochs=20 --save="${OUT_ROOT}/ckpts/resnet18"
  "./${BUILD_DIR}/cifar10" --dataset="${CIFAR_DIR}" --model=mobilenetv2 \
    --device=cuda --batch_size=128 --epochs=20 --save="${OUT_ROOT}/ckpts/mobilenetv2"
else
  echo "WARNING: CIFAR-10 directory ${CIFAR_DIR} not found; skipping 20-epoch runs."
fi

echo "=== [6/6] Optional 2-GPU DDP Verification ==="
NUM_GPUS=$(nvidia-smi -L | wc -l || echo 1)
if [ "${NUM_GPUS}" -ge 2 ]; then
  "./${BUILD_DIR}/infini_run" --nproc_per_node=2 "./${BUILD_DIR}/cifar10" \
    --model=resnet18 --device=cuda --verify_ddp_grad_sync
  "./${BUILD_DIR}/infini_run" --nproc_per_node=2 "./${BUILD_DIR}/cifar10" \
    --model=mobilenetv2 --device=cuda --verify_ddp_grad_sync
  "./${BUILD_DIR}/infini_run" --nproc_per_node=2 "./${BUILD_DIR}/cifar10" \
    --model=resnet18 --device=cuda --batch_size=128 \
    --benchmark_only --warmup_steps=10 --bench_steps=50
else
  echo "Single GPU detected (${NUM_GPUS}); run step 6 on a 2-GPU RTX 5090 instance."
fi

echo "ALL VERIFICATION STEPS COMPLETED."
