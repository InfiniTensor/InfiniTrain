#!/usr/bin/env bash
# Turnkey Linux container verification & benchmark pipeline for Track 2-2
# (InfiniTrain Vision Support: ResNet-18 + MobileNetV2 on CIFAR-10).
#
# Run INSIDE the Linux GPU container (never on local macOS):
#   bash example/cifar10/scripts/run_container_pipeline.sh --stage all --cuda-arch 120
#   bash example/cifar10/scripts/run_container_pipeline.sh --stage build --cuda-arch 120
#   bash example/cifar10/scripts/run_container_pipeline.sh --stage test
#   bash example/cifar10/scripts/run_container_pipeline.sh --stage align
#   bash example/cifar10/scripts/run_container_pipeline.sh --stage train
#   bash example/cifar10/scripts/run_container_pipeline.sh --stage ddp
#   bash example/cifar10/scripts/run_container_pipeline.sh --stage bench
#   bash example/cifar10/scripts/run_container_pipeline.sh --stage lint

set -euo pipefail

STAGE="all"
USE_CUDA="ON"
USE_NCCL="ON"
CUDA_ARCH="120"
BUILD_DIR="build"
DATASET_DIR="example/cifar10/data/cifar-10-batches-bin"
ARTIFACTS_DIR="example/cifar10/weights/container_runs"
EPOCHS=20
NPROC_DDP=2
JOBS="$(nproc 2>/dev/null || echo 8)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --use-cuda) USE_CUDA="$2"; shift 2 ;;
    --use-nccl) USE_NCCL="$2"; shift 2 ;;
    --cuda-arch) CUDA_ARCH="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --dataset-dir) DATASET_DIR="$2"; shift 2 ;;
    --artifacts-dir) ARTIFACTS_DIR="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --nproc-ddp) NPROC_DDP="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "${ARTIFACTS_DIR}"
SCRIPTS_DIR="example/cifar10/scripts"

run_build() {
  echo "=== [1/7] CMake Configure & Build (USE_CUDA=${USE_CUDA}, USE_NCCL=${USE_NCCL}, ARCH=${CUDA_ARCH}) ==="
  local cmake_args=(
    -S .
    -B "${BUILD_DIR}"
    -DCMAKE_BUILD_TYPE=Release
    -DUSE_CUDA="${USE_CUDA}"
    -DUSE_NCCL="${USE_NCCL}"
    -DBUILD_TEST=ON
  )
  if [[ "${USE_CUDA}" == "ON" ]]; then
    cmake_args+=(-DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}")
  fi
  cmake "${cmake_args[@]}"
  cmake --build "${BUILD_DIR}" -j "${JOBS}"
}

run_tests() {
  echo "=== [2/7] CTest Unit Suites (CPU + CUDA) ==="
  ctest --test-dir "${BUILD_DIR}" --output-on-failure -j 1
}

run_align() {
  echo "=== [3/7] PyTorch <-> InfiniTrain Operator & Model Numerical Alignment ==="
  local devices=("cpu")
  if [[ "${USE_CUDA}" == "ON" ]]; then
    devices+=("cuda")
  fi

  for dev in "${devices[@]}"; do
    local ops_ref="${ARTIFACTS_DIR}/ops_ref_${dev}"
    local ops_act="${ARTIFACTS_DIR}/ops_act_${dev}"
    python3 "${SCRIPTS_DIR}/export_pytorch_ref.py" --mode ops --device "${dev}" --output-dir "${ops_ref}"
    "${BUILD_DIR}/cifar10" --mode=align_ops --device="${dev}" \
      --align_ref_dir="${ops_ref}" --align_out_dir="${ops_act}"
    python3 "${SCRIPTS_DIR}/verify_alignment.py" align-ops \
      --ref-dir "${ops_ref}" --actual-dir "${ops_act}" --device "${dev}" \
      --json-out "${ARTIFACTS_DIR}/align_ops_${dev}.json"

    for model in resnet18 mobilenetv2; do
      local batch_list=("1" "8")
      local img_list=("32")
      if [[ "${dev}" == "cuda" ]]; then
        batch_list=("1" "8" "128")
        img_list=("32" "64")
      fi
      for bs in "${batch_list[@]}"; do
        for img in "${img_list[@]}"; do
          # Avoid huge memory/runtime for bs=128 & img=64; keep matrix practical.
          if [[ "${bs}" == "128" && "${img}" == "64" ]]; then
            continue
          fi
          local tag="${model}_${dev}_bs${bs}_img${img}"
          local ref_dir="${ARTIFACTS_DIR}/ref_${tag}"
          local act_dir="${ARTIFACTS_DIR}/act_${tag}"
          python3 "${SCRIPTS_DIR}/export_pytorch_ref.py" --mode model \
            --model "${model}" --device "${dev}" --batch-size "${bs}" \
            --image-size "${img}" --num-steps 5 --output-dir "${ref_dir}"
          "${BUILD_DIR}/cifar10" --mode=align --model="${model}" --device="${dev}" \
            --align_ref_dir="${ref_dir}" --align_out_dir="${act_dir}" --align_steps=5
          python3 "${SCRIPTS_DIR}/verify_alignment.py" align \
            --ref-dir "${ref_dir}" --actual-dir "${act_dir}" --device "${dev}" \
            --json-out "${ARTIFACTS_DIR}/align_${tag}.json"
        done
      done
    done
  done
}

run_train() {
  echo "=== [4/7] CIFAR-10 ${EPOCHS}-Epoch Training + Checkpoint Resume Equivalence ==="
  python3 "${SCRIPTS_DIR}/download_cifar10.py" --output-dir "$(dirname "${DATASET_DIR}")"
  local dev="cpu"
  if [[ "${USE_CUDA}" == "ON" ]]; then
    dev="cuda"
  fi

  # 1. ResNet-18 full epochs (save checkpoint at epoch 10 + final state_dict)
  "${BUILD_DIR}/cifar10" --mode=train --model=resnet18 --device="${dev}" --dtype=float32 \
    --dataset="${DATASET_DIR}" --batch_size=128 --num_epoch="${EPOCHS}" \
    --lr=0.1 --momentum=0.9 --weight_decay=5e-4 --lr_decay_style=cosine \
    --save="${ARTIFACTS_DIR}/ckpt_resnet18" --save_every_epoch=10 \
    --save_state_dict_bin="${ARTIFACTS_DIR}/resnet18_uninterrupted.bin" \
    --metrics_jsonl="${ARTIFACTS_DIR}/train_resnet18.jsonl"

  # 2. Resume ResNet-18 from epoch 10 checkpoint -> run to final epoch and compare
  local ep10_dir
  ep10_dir="$(find "${ARTIFACTS_DIR}/ckpt_resnet18" -maxdepth 1 -type d -name 'iter_*' | sort | head -n 1)"
  if [[ -n "${ep10_dir}" ]]; then
    "${BUILD_DIR}/cifar10" --mode=train --model=resnet18 --device="${dev}" --dtype=float32 \
      --dataset="${DATASET_DIR}" --batch_size=128 --num_epoch="${EPOCHS}" \
      --lr=0.1 --momentum=0.9 --weight_decay=5e-4 --lr_decay_style=cosine \
      --load="${ep10_dir}" \
      --save_state_dict_bin="${ARTIFACTS_DIR}/resnet18_resumed.bin" \
      --metrics_jsonl="${ARTIFACTS_DIR}/train_resnet18_resumed.jsonl"
    python3 "${SCRIPTS_DIR}/verify_alignment.py" exact \
      --a "${ARTIFACTS_DIR}/resnet18_uninterrupted.bin" \
      --b "${ARTIFACTS_DIR}/resnet18_resumed.bin" --tol 1e-4
  fi

  # 3. MobileNetV2 full epochs (FP32) + BF16 & FP16+GradScaler on CUDA
  "${BUILD_DIR}/cifar10" --mode=train --model=mobilenetv2 --device="${dev}" --dtype=float32 \
    --dataset="${DATASET_DIR}" --batch_size=128 --num_epoch="${EPOCHS}" \
    --lr=0.1 --momentum=0.9 --weight_decay=5e-4 --lr_decay_style=cosine \
    --save="${ARTIFACTS_DIR}/ckpt_mobilenetv2" --save_every_epoch=10 \
    --metrics_jsonl="${ARTIFACTS_DIR}/train_mobilenetv2.jsonl"

  if [[ "${USE_CUDA}" == "ON" ]]; then
    for model in resnet18 mobilenetv2; do
      for dtype in bfloat16 float16; do
        "${BUILD_DIR}/cifar10" --mode=train --model="${model}" --device=cuda --dtype="${dtype}" \
          --dataset="${DATASET_DIR}" --batch_size=128 --num_epoch="${EPOCHS}" \
          --lr=0.1 --momentum=0.9 --weight_decay=5e-4 --lr_decay_style=cosine \
          --metrics_jsonl="${ARTIFACTS_DIR}/train_${model}_${dtype}.jsonl"
      done
    done
  fi
}

run_ddp() {
  echo "=== [5/7] Multi-GPU DDP Verification (infini_run nproc=${NPROC_DDP}) ==="
  if [[ "${USE_CUDA}" != "ON" || "${USE_NCCL}" != "ON" ]]; then
    echo "Skipping DDP stage (requires USE_CUDA=ON and USE_NCCL=ON)"
    return
  fi

  python3 "${SCRIPTS_DIR}/download_cifar10.py" --output-dir "$(dirname "${DATASET_DIR}")"

  # 1. Gradient synchronization checks:
  #    (a) Split-batch: distinct local grads average to identical synced grads
  #    (b) Same-input: synced DDP grads match standalone single-GPU grads <= 1e-5
  local ddp_ref="${ARTIFACTS_DIR}/ddp_grad_ref"
  local ddp_split_out="${ARTIFACTS_DIR}/ddp_grad_split"
  local ddp_same_out="${ARTIFACTS_DIR}/ddp_grad_same"
  python3 "${SCRIPTS_DIR}/export_pytorch_ref.py" --mode model \
    --model resnet18 --device cuda --batch-size 8 --image-size 32 \
    --num-steps 1 --output-dir "${ddp_ref}"

  "${BUILD_DIR}/infini_run" --nproc_per_node="${NPROC_DDP}" \
    "${BUILD_DIR}/cifar10" --mode=verify_ddp_grad --model=resnet18 --device=cuda \
    --verify_ddp_split_batch=true --align_ref_dir="${ddp_ref}" --align_out_dir="${ddp_split_out}"
  python3 "${SCRIPTS_DIR}/verify_alignment.py" ddp-grads \
    --dir "${ddp_split_out}" --world-size "${NPROC_DDP}" \
    --sync-tol 1e-6 --avg-tol 1e-5 --min-local-diff 1e-4

  "${BUILD_DIR}/infini_run" --nproc_per_node="${NPROC_DDP}" \
    "${BUILD_DIR}/cifar10" --mode=verify_ddp_grad --model=resnet18 --device=cuda \
    --verify_ddp_split_batch=false --align_ref_dir="${ddp_ref}" --align_out_dir="${ddp_same_out}"
  python3 "${SCRIPTS_DIR}/verify_alignment.py" exact \
    --a "${ddp_same_out}/ddp_rank_0_grads.bin" \
    --b "${ddp_same_out}/ddp_rank_1_grads.bin" --tol 1e-5
  python3 "${SCRIPTS_DIR}/verify_alignment.py" exact \
    --a "${ddp_same_out}/ddp_rank_0_grads.bin" \
    --b "${ddp_same_out}/ddp_rank_0_local_grads.bin" --tol 1e-5

  # 2. 2-GPU ResNet-18 + MobileNetV2 DDP training + sample index sharding + DDP checkpoint resume
  for model in resnet18 mobilenetv2; do
    local idx_dir="${ARTIFACTS_DIR}/ddp_indices_${model}"
    rm -rf "${idx_dir}"
    "${BUILD_DIR}/infini_run" --nproc_per_node="${NPROC_DDP}" \
      "${BUILD_DIR}/cifar10" --mode=train --model="${model}" --device=cuda \
      --dataset="${DATASET_DIR}" --batch_size=128 --num_epoch=2 \
      --lr=0.1 --momentum=0.9 --weight_decay=5e-4 --lr_decay_style=cosine \
      --dump_indices_dir="${idx_dir}" \
      --save="${ARTIFACTS_DIR}/ckpt_ddp_${model}" --save_every_epoch=1 \
      --save_state_dict_bin="${ARTIFACTS_DIR}/ddp_${model}_uninterrupted.bin" \
      --metrics_jsonl="${ARTIFACTS_DIR}/ddp_${model}.jsonl"
    python3 "${SCRIPTS_DIR}/verify_alignment.py" ddp-indices \
      --files "${idx_dir}/rank_0_epoch_0.txt" "${idx_dir}/rank_1_epoch_0.txt" \
      --total 50000
  done

  local ddp_ep1_dir
  ddp_ep1_dir="$(find "${ARTIFACTS_DIR}/ckpt_ddp_resnet18" -maxdepth 1 -type d -name 'iter_*' | sort | head -n 1)"
  if [[ -n "${ddp_ep1_dir}" ]]; then
    "${BUILD_DIR}/infini_run" --nproc_per_node="${NPROC_DDP}" \
      "${BUILD_DIR}/cifar10" --mode=train --model=resnet18 --device=cuda \
      --dataset="${DATASET_DIR}" --batch_size=128 --num_epoch=2 \
      --lr=0.1 --momentum=0.9 --weight_decay=5e-4 --lr_decay_style=cosine \
      --load="${ddp_ep1_dir}" \
      --save_state_dict_bin="${ARTIFACTS_DIR}/ddp_resnet18_resumed.bin" \
      --metrics_jsonl="${ARTIFACTS_DIR}/ddp_resnet18_resumed.jsonl"
    python3 "${SCRIPTS_DIR}/verify_alignment.py" exact \
      --a "${ARTIFACTS_DIR}/ddp_resnet18_uninterrupted.bin" \
      --b "${ARTIFACTS_DIR}/ddp_resnet18_resumed.bin" --tol 1e-4
  fi

  # 3. 1-GPU vs 2-GPU DDP throughput scaling benchmark (32x32 & 224x224)
  local ddp_bench="${ARTIFACTS_DIR}/bench_ddp_scaling.jsonl"
  rm -f "${ddp_bench}"
  for model in resnet18 mobilenetv2; do
    for dtype in float32 bfloat16; do
      "${BUILD_DIR}/cifar10" --mode=bench --model="${model}" --device=cuda \
        --dtype="${dtype}" --batch_size=128 --image_size=32 \
        --warmup_steps=5 --bench_steps=30 --metrics_jsonl="${ddp_bench}"
      "${BUILD_DIR}/infini_run" --nproc_per_node="${NPROC_DDP}" \
        "${BUILD_DIR}/cifar10" --mode=bench --model="${model}" --device=cuda \
        --dtype="${dtype}" --batch_size=128 --image_size=32 \
        --warmup_steps=5 --bench_steps=30 --metrics_jsonl="${ddp_bench}"

      local bs_224=64
      if [[ "${model}" == "mobilenetv2" ]]; then
        if [[ "${dtype}" == "float32" ]]; then
          bs_224=16
        else
          bs_224=32
        fi
      fi
      "${BUILD_DIR}/cifar10" --mode=bench --model="${model}" --device=cuda \
        --dtype="${dtype}" --batch_size="${bs_224}" --image_size=224 \
        --warmup_steps=3 --bench_steps=15 --metrics_jsonl="${ddp_bench}"
      "${BUILD_DIR}/infini_run" --nproc_per_node="${NPROC_DDP}" \
        "${BUILD_DIR}/cifar10" --mode=bench --model="${model}" --device=cuda \
        --dtype="${dtype}" --batch_size="${bs_224}" --image_size=224 \
        --warmup_steps=3 --bench_steps=15 --metrics_jsonl="${ddp_bench}"
    done
  done
}

run_bench() {
  echo "=== [6/7] Performance Matrix (InfiniTrain vs PyTorch) ==="
  local dev="cpu"
  if [[ "${USE_CUDA}" == "ON" ]]; then
    dev="cuda"
  fi
  local out_jsonl="${ARTIFACTS_DIR}/bench_${dev}.jsonl"
  local tf32_jsonl="${ARTIFACTS_DIR}/bench_cuda_tf32.jsonl"
  local cudnn_bench_jsonl="${ARTIFACTS_DIR}/bench_cuda_cudnn_benchmark.jsonl"
  rm -f "${out_jsonl}" "${tf32_jsonl}" "${cudnn_bench_jsonl}"

  for model in resnet18 mobilenetv2; do
    for bs in 32 64 128 256; do
      "${BUILD_DIR}/cifar10" --mode=bench --model="${model}" --device="${dev}" \
        --dtype=float32 --batch_size="${bs}" --image_size=32 \
        --warmup_steps=5 --bench_steps=20 --metrics_jsonl="${out_jsonl}"
      python3 "${SCRIPTS_DIR}/benchmark_pytorch.py" --model "${model}" \
        --device "${dev}" --dtype float32 --batch-size "${bs}" --image-size 32 \
        --warmup-steps 5 --bench-steps 20 --metrics-jsonl "${out_jsonl}"
    done
    if [[ "${USE_CUDA}" == "ON" ]]; then
      for dtype in bfloat16 float16; do
        "${BUILD_DIR}/cifar10" --mode=bench --model="${model}" --device=cuda \
          --dtype="${dtype}" --batch_size=128 --image_size=32 \
          --warmup_steps=5 --bench_steps=20 --metrics_jsonl="${out_jsonl}"
        python3 "${SCRIPTS_DIR}/benchmark_pytorch.py" --model "${model}" \
          --device cuda --dtype "${dtype}" --batch-size 128 --image-size 32 \
          --warmup-steps 5 --bench-steps 20 --metrics-jsonl "${out_jsonl}"
      done
      INFINI_ALLOW_TF32=1 "${BUILD_DIR}/cifar10" --mode=bench --model="${model}" --device=cuda \
        --dtype=float32 --batch_size=128 --image_size=32 \
        --warmup_steps=5 --bench_steps=20 --metrics_jsonl="${tf32_jsonl}"
      python3 "${SCRIPTS_DIR}/benchmark_pytorch.py" --model "${model}" \
        --device cuda --dtype float32 --allow-tf32 --batch-size 128 --image-size 32 \
        --warmup-steps 5 --bench-steps 20 --metrics-jsonl "${tf32_jsonl}"
      for dtype in float32 bfloat16 float16; do
        python3 "${SCRIPTS_DIR}/benchmark_pytorch.py" --model "${model}" \
          --device cuda --dtype "${dtype}" --cudnn-benchmark --batch-size 128 \
          --image-size 32 --warmup-steps 5 --bench-steps 20 \
          --metrics-jsonl "${cudnn_bench_jsonl}"
      done
    fi
  done
}

run_lint() {
  echo "=== [7/7] Upstream CI Code Quality Checks (clang-format-16, black, clang-tidy-18, iwyu) ==="
  if command -v clang-format-16 >/dev/null 2>&1; then
    python3 scripts/clang_format_diff.py --all --check --clang-format clang-format-16
    git ls-files --others --exclude-standard -- '*.h' '*.cc' '*.cu' '*.cuh' \
      | xargs -r clang-format-16 --dry-run --Werror
  else
    echo "clang-format-16 not installed; skipping"
  fi
  if python3 -m black --version >/dev/null 2>&1; then
    python3 -m black --check scripts infini_train example
  else
    echo "black not installed; skipping"
  fi
  if [[ -f build/clang-tidy-plugin/InfiniTrainTidy.so && -f build/lint/compile_commands.json ]]; then
    python3 scripts/clang_tidy.py --all --build-dir build/lint \
      --load-plugin build/clang-tidy-plugin/InfiniTrainTidy.so
  else
    echo "clang-tidy build/lint not configured; see .github/workflows/clang-tidy.yaml"
  fi
  if command -v iwyu_tool >/dev/null 2>&1 && [[ -f build/lint/compile_commands.json ]]; then
    python3 scripts/iwyu.py --all --build-dir build/lint
  else
    echo "iwyu not configured; see .github/workflows/iwyu.yaml"
  fi
}

case "${STAGE}" in
  build) run_build ;;
  test) run_tests ;;
  align) run_align ;;
  train) run_train ;;
  ddp) run_ddp ;;
  bench) run_bench ;;
  lint) run_lint ;;
  all)
    run_build
    run_tests
    run_align
    run_train
    run_ddp
    run_bench
    run_lint
    ;;
  *)
    echo "Unknown --stage '${STAGE}'" >&2
    exit 2
    ;;
esac
