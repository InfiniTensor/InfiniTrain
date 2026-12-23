#!/usr/bin/env bash
# Turnkey Linux container verification & benchmark pipeline for Track 2-2
# (InfiniTrain Vision Support: ResNet-18 + MobileNetV2 on CIFAR-10).
#
# Run INSIDE the Linux GPU container (never on local macOS):
#   bash example/cifar10/scripts/run_container_pipeline.sh --stage all --cuda-arch 120
#   bash example/cifar10/scripts/run_container_pipeline.sh --stage align --diagnostic-align
#   bash example/cifar10/scripts/run_container_pipeline.sh --stage build --cuda-arch 120
#   bash example/cifar10/scripts/run_container_pipeline.sh --stage test
#   bash example/cifar10/scripts/run_container_pipeline.sh --stage train
#   bash example/cifar10/scripts/run_container_pipeline.sh --stage ddp
#   bash example/cifar10/scripts/run_container_pipeline.sh --stage bench
#   bash example/cifar10/scripts/run_container_pipeline.sh --stage lint

set -euo pipefail

STAGE="all"
USE_CUDA="ON"
USE_NCCL="ON"
USE_ONEDNN_VISION="OFF"
USE_CUDNN_VISION="OFF"
DETERMINISTIC_CUDA=0
CUDA_ARCH="120"
BUILD_DIR="build"
DATASET_DIR="example/cifar10/data/cifar-10-batches-bin"
ARTIFACTS_DIR="example/cifar10/weights/container_runs"
EPOCHS=20
BENCH_WARMUP=20
BENCH_STEPS=50
NPROC_DDP=2
JOBS="$(nproc 2>/dev/null || echo 8)"
ALIGN_MODE="strict"
FULL_CPU_ALIGN=0
PYTHON_BIN="${PYTHON_BIN:-python3}"
SCRIPTS_DIR="${SCRIPTS_DIR:-example/cifar10/scripts}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --use-cuda) USE_CUDA="$2"; shift 2 ;;
    --use-nccl) USE_NCCL="$2"; shift 2 ;;
    --use-onednn-vision) USE_ONEDNN_VISION="$2"; shift 2 ;;
    --use-cudnn-vision) USE_CUDNN_VISION="$2"; shift 2 ;;
    --deterministic-cuda) DETERMINISTIC_CUDA=1; shift ;;
    --cuda-arch) CUDA_ARCH="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --dataset-dir) DATASET_DIR="$2"; shift 2 ;;
    --artifacts-dir) ARTIFACTS_DIR="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --bench-warmup) BENCH_WARMUP="$2"; shift 2 ;;
    --bench-steps) BENCH_STEPS="$2"; shift 2 ;;
    --nproc-ddp) NPROC_DDP="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --align-mode) ALIGN_MODE="$2"; shift 2 ;;
    --diagnostic-align) ALIGN_MODE="diagnostic"; shift 1 ;;
    --full-cpu-align) FULL_CPU_ALIGN=1; shift 1 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

for opt in USE_CUDA USE_NCCL USE_ONEDNN_VISION USE_CUDNN_VISION; do
  case "${!opt}" in
    ON|OFF) ;;
    *) echo "$opt expects ON or OFF" >&2; exit 2 ;;
  esac
done
CUDA_REF_ARGS=()
if [[ "$USE_CUDNN_VISION" == ON || "$DETERMINISTIC_CUDA" == 1 ]]; then
  [[ "$USE_CUDA" == ON ]] || { echo "CUDA options require --use-cuda ON" >&2; exit 2; }
fi
if [[ "$DETERMINISTIC_CUDA" == 1 ]]; then
  export CUBLAS_WORKSPACE_CONFIG=:4096:8 INFINI_ALLOW_TF32=0
  CUDA_REF_ARGS+=(--deterministic)
fi

case "${ALIGN_MODE}" in
  strict|diagnostic) ;;
  *) echo "Unknown --align-mode '${ALIGN_MODE}' (expected strict|diagnostic)" >&2; exit 2 ;;
esac

mkdir -p "${ARTIFACTS_DIR}"
ARTIFACTS_DIR="$(mktemp -d "${ARTIFACTS_DIR}/run.XXXXXXXX")"
echo "Run directory: ${ARTIFACTS_DIR}"
LEDGER_FILE="${ARTIFACTS_DIR}/pipeline_ledger.tsv"
SUMMARY_JSON="${ARTIFACTS_DIR}/pipeline_summary.json"
DEFERRED_EXIT=0

CURRENT_STAGE=""
CURRENT_CASE=""

record_entry() {
  local kind="$1"
  local name="$2"
  local status="$3"
  local code="$4"
  local artifact="$5"
  printf '%s\t%s\t%s\t%s\t%s\n' "${kind}" "${name}" "${status}" "${code}" "${artifact}" >> "${LEDGER_FILE}"
}

align_shapes() {
  if [[ "$1" == cuda || "$FULL_CPU_ALIGN" == 1 ]]; then
    printf '%s\n' "1 32" "1 64" "8 32" "8 64" "128 32"
  else
    printf '%s\n' "1 32" "8 32"
  fi
}

register_planned_items() {
  local planned_stages=()
  if [[ "${STAGE}" == "all" ]]; then
    planned_stages=(build test align train ddp bench lint)
  else
    planned_stages=("${STAGE}")
  fi

  local st
  for st in "${planned_stages[@]}"; do
    record_entry "stage" "${st}" "NOT_RUN" "" ""
  done

  if [[ "${STAGE}" == "all" || "${STAGE}" == "align" ]]; then
    local devices=("cpu")
    if [[ "${USE_CUDA}" == "ON" ]]; then
      devices+=("cuda")
    fi
    local dev model bs img
    for dev in "${devices[@]}"; do
      record_entry "align_case" "align_ops_${dev}" "NOT_RUN" "" "${ARTIFACTS_DIR}/align_ops_${dev}.json"
      for model in resnet18 mobilenetv2; do
        while read -r bs img; do
          local tag="${model}_${dev}_bs${bs}_img${img}"
          record_entry "align_case" "align_${tag}" "NOT_RUN" "" "${ARTIFACTS_DIR}/align_${tag}.json"
        done < <(align_shapes "$dev")
      done
    done
  fi
}

finalize_summary() {
  local exit_code=$?
  set +e
  if [[ ${exit_code} -ne 0 ]]; then
    if [[ -n "${CURRENT_CASE}" ]]; then
      record_entry "align_case" "${CURRENT_CASE}" "ERROR" "${exit_code}" ""
      CURRENT_CASE=""
    fi
    if [[ -n "${CURRENT_STAGE}" ]]; then
      record_entry "stage" "${CURRENT_STAGE}" "ERROR" "${exit_code}" ""
      CURRENT_STAGE=""
    fi
  fi

  "${PYTHON_BIN}" - "${LEDGER_FILE}" "${SUMMARY_JSON}" "${STAGE}" "${ALIGN_MODE}" "${exit_code}" "${DETERMINISTIC_CUDA}" <<'PY'
import json
import sys
from collections import OrderedDict
from pathlib import Path

ledger_path = Path(sys.argv[1])
summary_path = Path(sys.argv[2])
stage = sys.argv[3]
align_mode = sys.argv[4]
exit_code = int(sys.argv[5])

stages = OrderedDict()
align_cases = OrderedDict()

if ledger_path.exists():
    for raw in ledger_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        parts = raw.split("\t")
        while len(parts) < 5:
            parts.append("")
        kind, name, status, code_s, artifact = parts[:5]
        target = stages if kind == "stage" else align_cases
        prev = target.get(name, {})
        target[name] = {
            "name": name,
            "status": status,
            "exit_code": int(code_s) if code_s != "" else prev.get("exit_code"),
            "artifact": artifact or prev.get("artifact", ""),
        }

stage_list = list(stages.values())
case_list = list(align_cases.values())
failed_stages = [s["name"] for s in stage_list if s["status"] in ("NUMERIC_FAIL", "ERROR")]
not_run_stages = [s["name"] for s in stage_list if s["status"] == "NOT_RUN"]
failed_cases = [c["name"] for c in case_list if c["status"] in ("NUMERIC_FAIL", "ERROR")]
not_run_cases = [c["name"] for c in case_list if c["status"] == "NOT_RUN"]
incomplete = exit_code == 0 and (
    not stages or any(row["status"] != "PASS" for row in stage_list + case_list)
)
if incomplete:
    exit_code = 2

payload = {
    "run_dir": str(summary_path.parent.resolve()),
    "stage": stage,
    "align_mode": align_mode,
    "deterministic_cuda_reference": sys.argv[6] == "1",
    "exit_code": exit_code,
    "passed": exit_code == 0 and not (failed_stages or failed_cases or not_run_stages or not_run_cases),
    "stages": stage_list,
    "align_cases": case_list,
    "failed_stages": failed_stages,
    "not_run_stages": not_run_stages,
    "failed_align_cases": failed_cases,
    "not_run_align_cases": not_run_cases,
}
summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
# Publish the last completed run atomically for callers using the old path.
pending = summary_path.with_suffix(".pending")
pending.write_bytes(summary_path.read_bytes())
pending.replace(summary_path.parent.parent / summary_path.name)

print("\n=== Pipeline Summary ===")
print(f"stage={stage} align_mode={align_mode} exit_code={exit_code}")
for s in stage_list:
    print(f"  [stage] {s['name']:10s} -> {s['status']}")
if case_list:
    counts = {}
    for c in case_list:
        counts[c["status"]] = counts.get(c["status"], 0) + 1
    print(f"  [align_cases] total={len(case_list)} counts={counts}")
    for c in case_list:
        if c["status"] != "PASS":
            print(f"    - {c['name']}: {c['status']} (exit={c['exit_code']})")
print(f"Summary JSON: {summary_path}")
if incomplete:
    sys.exit(2)
PY
  local summary_status=$?
  if [[ ${summary_status} -eq 2 && ${exit_code} -eq 0 ]]; then
    echo "Pipeline did not complete every planned check" >&2
    exit 2
  fi
  if [[ ${summary_status} -ne 0 ]]; then
    echo "Failed to publish pipeline summary" >&2
    exit 2
  fi
  exit "${exit_code}"
}

trap finalize_summary EXIT
register_planned_items

run_build() {
  CURRENT_STAGE="build"
  echo "=== [1/7] CMake Configure & Build (USE_CUDA=${USE_CUDA}, USE_NCCL=${USE_NCCL}, ARCH=${CUDA_ARCH}) ==="
  local cmake_args=(
    -S .
    -B "${BUILD_DIR}"
    -DCMAKE_BUILD_TYPE=Release
    -DUSE_CUDA="${USE_CUDA}"
    -DUSE_NCCL="${USE_NCCL}"
    -DUSE_ONEDNN_VISION="${USE_ONEDNN_VISION}"
    -DUSE_CUDNN_VISION="${USE_CUDNN_VISION}"
    -DBUILD_TEST=ON
  )
  if [[ "${USE_CUDA}" == "ON" ]]; then
    cmake_args+=(-DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}")
  fi
  local var
  for var in MKL_INCLUDE_DIR MKL_LIBRARY SLEEF_INCLUDE_DIR SLEEF_LIBRARY dnnl_DIR CUDNN_FRONTEND_INCLUDE_DIR; do
    if [[ -n "${!var:-}" ]]; then cmake_args+=("-D${var}=${!var}"); fi
  done
  cmake "${cmake_args[@]}"
  cmake --build "${BUILD_DIR}" -j "${JOBS}"
  record_entry "stage" "build" "PASS" "0" ""
  CURRENT_STAGE=""
}

run_tests() {
  CURRENT_STAGE="test"
  echo "=== [2/7] CTest Unit Suites (CPU + CUDA) ==="
  ctest --test-dir "${BUILD_DIR}" --no-tests=error --output-on-failure -j 1
  record_entry "stage" "test" "PASS" "0" ""
  CURRENT_STAGE=""
}

run_verify_case() {
  local case_name="$1"
  local json_out="$2"
  shift 2

  local rc=0
  if "$@"; then
    rc=0
  else
    rc=$?
  fi

  if [[ ${rc} -eq 0 ]]; then
    record_entry "align_case" "${case_name}" "PASS" "0" "${json_out}"
    CURRENT_CASE=""
    return 0
  fi

  # Exit 1 with a complete non-empty JSON report indicates a strict numeric
  # mismatch (distinct from exit >= 2 structural/IO/non-finite errors).
  if [[ ${rc} -eq 1 && -s "${json_out}" ]]; then
    record_entry "align_case" "${case_name}" "NUMERIC_FAIL" "1" "${json_out}"
    CURRENT_CASE=""
    if [[ "${ALIGN_MODE}" == "diagnostic" ]]; then
      echo "[DIAGNOSTIC] ${case_name} exceeded strict numeric threshold (exit 1); continuing independent cases." >&2
      return 10
    fi
    return 1
  fi

  record_entry "align_case" "${case_name}" "ERROR" "${rc}" "${json_out}"
  CURRENT_CASE=""
  echo "[ERROR] ${case_name} aborted with structural/runtime error (exit ${rc})." >&2
  return "${rc}"
}

run_align() {
  CURRENT_STAGE="align"
  echo "=== [3/7] PyTorch <-> InfiniTrain Operator & Model Numerical Alignment (mode=${ALIGN_MODE}) ==="
  local devices=("cpu")
  if [[ "${USE_CUDA}" == "ON" ]]; then
    devices+=("cuda")
  fi

  local numeric_failures=0
  local dev model bs img
  for dev in "${devices[@]}"; do
    local ref_args=()
    if [[ "$dev" == cuda && ${#CUDA_REF_ARGS[@]} -gt 0 ]]; then ref_args=("${CUDA_REF_ARGS[@]}"); fi
    local ops_case="align_ops_${dev}"
    local ops_ref="${ARTIFACTS_DIR}/ops_ref_${dev}"
    local ops_act="${ARTIFACTS_DIR}/ops_act_${dev}"
    local ops_json="${ARTIFACTS_DIR}/${ops_case}.json"
    CURRENT_CASE="${ops_case}"

    "${PYTHON_BIN}" "${SCRIPTS_DIR}/export_pytorch_ref.py" --mode ops --device "${dev}" --output-dir "${ops_ref}" ${ref_args[@]+"${ref_args[@]}"}
    "${BUILD_DIR}/cifar10" --mode=align_ops --device="${dev}" \
      --align_ref_dir="${ops_ref}" --align_out_dir="${ops_act}"

    local vrc=0
    if run_verify_case "${ops_case}" "${ops_json}" \
      "${PYTHON_BIN}" "${SCRIPTS_DIR}/verify_alignment.py" align-ops \
      --ref-dir "${ops_ref}" --actual-dir "${ops_act}" --device "${dev}" \
      --json-out "${ops_json}"; then
      vrc=0
    else
      vrc=$?
    fi
    if [[ ${vrc} -eq 10 ]]; then
      numeric_failures=$((numeric_failures + 1))
    elif [[ ${vrc} -ne 0 ]]; then
      record_entry "stage" "align" "$([[ ${vrc} -eq 1 ]] && echo NUMERIC_FAIL || echo ERROR)" "${vrc}" ""
      CURRENT_STAGE=""
      return "${vrc}"
    fi

    for model in resnet18 mobilenetv2; do
      while read -r bs img; do
        local tag="${model}_${dev}_bs${bs}_img${img}"
        local case_name="align_${tag}"
        local ref_dir="${ARTIFACTS_DIR}/ref_${tag}"
        local act_dir="${ARTIFACTS_DIR}/act_${tag}"
        local case_json="${ARTIFACTS_DIR}/${case_name}.json"
        CURRENT_CASE="${case_name}"

        "${PYTHON_BIN}" "${SCRIPTS_DIR}/export_pytorch_ref.py" --mode model \
          --model "${model}" --device "${dev}" --batch-size "${bs}" \
          --image-size "${img}" --num-steps 5 --output-dir "${ref_dir}" ${ref_args[@]+"${ref_args[@]}"}
        "${BUILD_DIR}/cifar10" --mode=align --model="${model}" --device="${dev}" \
          --align_ref_dir="${ref_dir}" --align_out_dir="${act_dir}" --align_steps=5

        local mrc=0
        if run_verify_case "${case_name}" "${case_json}" \
          "${PYTHON_BIN}" "${SCRIPTS_DIR}/verify_alignment.py" align \
          --ref-dir "${ref_dir}" --actual-dir "${act_dir}" --device "${dev}" \
          --json-out "${case_json}"; then
          mrc=0
        else
          mrc=$?
        fi
        if [[ ${mrc} -eq 10 ]]; then
          numeric_failures=$((numeric_failures + 1))
        elif [[ ${mrc} -ne 0 ]]; then
          record_entry "stage" "align" "$([[ ${mrc} -eq 1 ]] && echo NUMERIC_FAIL || echo ERROR)" "${mrc}" ""
          CURRENT_STAGE=""
          return "${mrc}"
        fi
      done < <(align_shapes "$dev")
    done
  done

  if [[ ${numeric_failures} -gt 0 ]]; then
    record_entry "stage" "align" "NUMERIC_FAIL" "1" ""
    CURRENT_STAGE=""
    echo "[ALIGN FAIL] ${numeric_failures} alignment case(s) exceeded strict official thresholds." >&2
    if [[ "${STAGE}" == "all" && "${ALIGN_MODE}" == "diagnostic" ]]; then
      DEFERRED_EXIT=1
      return 0
    fi
    return 1
  fi

  record_entry "stage" "align" "PASS" "0" ""
  CURRENT_STAGE=""
}

run_train() {
  CURRENT_STAGE="train"
  echo "=== [4/7] CIFAR-10 ${EPOCHS}-Epoch Training + Checkpoint Resume Equivalence ==="
  "${PYTHON_BIN}" "${SCRIPTS_DIR}/download_cifar10.py" --output-dir "$(dirname "${DATASET_DIR}")"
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
  if (( EPOCHS > 10 )); then
    # CIFAR-10 has ceil(50000/128) = 391 steps per epoch.
    local ep10_dir="${ARTIFACTS_DIR}/ckpt_resnet18/iter_0003910"
    "${BUILD_DIR}/cifar10" --mode=train --model=resnet18 --device="${dev}" --dtype=float32 \
      --dataset="${DATASET_DIR}" --batch_size=128 --num_epoch="${EPOCHS}" \
      --lr=0.1 --momentum=0.9 --weight_decay=5e-4 --lr_decay_style=cosine \
      --load="${ep10_dir}" \
      --save_state_dict_bin="${ARTIFACTS_DIR}/resnet18_resumed.bin" \
      --metrics_jsonl="${ARTIFACTS_DIR}/train_resnet18_resumed.jsonl"
    "${PYTHON_BIN}" "${SCRIPTS_DIR}/verify_alignment.py" exact \
      --a "${ARTIFACTS_DIR}/resnet18_uninterrupted.bin" \
      --b "${ARTIFACTS_DIR}/resnet18_resumed.bin" --tol 0
  else
    echo "Epoch-10 resume skipped: --epochs must exceed 10 to exercise continuation."
  fi

  # 3. MobileNetV2 full epochs (FP32) + BF16 & FP16+GradScaler on CUDA
  "${BUILD_DIR}/cifar10" --mode=train --model=mobilenetv2 --device="${dev}" --dtype=float32 \
    --dataset="${DATASET_DIR}" --batch_size=128 --num_epoch="${EPOCHS}" \
    --lr=0.1 --momentum=0.9 --weight_decay=5e-4 --lr_decay_style=cosine \
    --save="${ARTIFACTS_DIR}/ckpt_mobilenetv2" --save_every_epoch=10 \
    --metrics_jsonl="${ARTIFACTS_DIR}/train_mobilenetv2.jsonl"

  if [[ "${USE_CUDA}" == "ON" ]]; then
    local model dtype
    for model in resnet18 mobilenetv2; do
      for dtype in bfloat16 float16; do
        "${BUILD_DIR}/cifar10" --mode=train --model="${model}" --device=cuda --dtype="${dtype}" \
          --dataset="${DATASET_DIR}" --batch_size=128 --num_epoch="${EPOCHS}" \
          --lr=0.1 --momentum=0.9 --weight_decay=5e-4 --lr_decay_style=cosine \
          --metrics_jsonl="${ARTIFACTS_DIR}/train_${model}_${dtype}.jsonl"
      done
    done
  fi
  record_entry "stage" "train" "PASS" "0" ""
  CURRENT_STAGE=""
}

run_ddp() {
  CURRENT_STAGE="ddp"
  echo "=== [5/7] Multi-GPU DDP Verification (infini_run nproc=${NPROC_DDP}) ==="
  if [[ "${USE_CUDA}" != "ON" || "${USE_NCCL}" != "ON" ]]; then
    echo "Skipping DDP stage (requires USE_CUDA=ON and USE_NCCL=ON)"
    record_entry "stage" "ddp" "SKIPPED" "0" ""
    CURRENT_STAGE=""
    return
  fi
  if [[ ! "${NPROC_DDP}" =~ ^[1-9][0-9]*$ || "${NPROC_DDP}" == 1 ]]; then
    echo "--nproc-ddp must be an integer >= 2" >&2
    return 2
  fi

  "${PYTHON_BIN}" "${SCRIPTS_DIR}/download_cifar10.py" --output-dir "$(dirname "${DATASET_DIR}")"

  # 1. Gradient synchronization checks (both ResNet-18 and MobileNetV2):
  #    (a) Split-batch: distinct local grads average to identical synced grads
  #    (b) Same-input: synced DDP grads match standalone single-GPU grads <= 1e-5
  local grad_model
  for grad_model in resnet18 mobilenetv2; do
    local suffix=""
    if [[ "${grad_model}" != "resnet18" ]]; then
      suffix="_${grad_model}"
    fi
    local ddp_ref="${ARTIFACTS_DIR}/ddp_grad_ref${suffix}"
    local ddp_split_out="${ARTIFACTS_DIR}/ddp_grad_split${suffix}"
    local ddp_same_out="${ARTIFACTS_DIR}/ddp_grad_same${suffix}"
    "${PYTHON_BIN}" "${SCRIPTS_DIR}/export_pytorch_ref.py" --mode model \
      --model "${grad_model}" --device cuda --batch-size 8 --image-size 32 \
      --num-steps 1 --output-dir "${ddp_ref}" ${CUDA_REF_ARGS[@]+"${CUDA_REF_ARGS[@]}"}

    "${BUILD_DIR}/infini_run" --nproc_per_node="${NPROC_DDP}" \
      "${BUILD_DIR}/cifar10" --mode=verify_ddp_grad --model="${grad_model}" --device=cuda \
      --verify_ddp_split_batch=true --align_ref_dir="${ddp_ref}" --align_out_dir="${ddp_split_out}"
    "${PYTHON_BIN}" "${SCRIPTS_DIR}/verify_alignment.py" ddp-grads \
      --dir "${ddp_split_out}" --world-size "${NPROC_DDP}" \
      --sync-tol 1e-6 --avg-tol 1e-5 --min-local-diff 1e-4

    "${BUILD_DIR}/infini_run" --nproc_per_node="${NPROC_DDP}" \
      "${BUILD_DIR}/cifar10" --mode=verify_ddp_grad --model="${grad_model}" --device=cuda \
      --verify_ddp_split_batch=false --align_ref_dir="${ddp_ref}" --align_out_dir="${ddp_same_out}"
    "${PYTHON_BIN}" "${SCRIPTS_DIR}/verify_alignment.py" exact \
      --a "${ddp_same_out}/ddp_rank_0_grads.bin" \
      --b "${ddp_same_out}/ddp_rank_1_grads.bin" --tol 1e-5
    "${PYTHON_BIN}" "${SCRIPTS_DIR}/verify_alignment.py" exact \
      --a "${ddp_same_out}/ddp_rank_0_grads.bin" \
      --b "${ddp_same_out}/ddp_rank_0_local_grads.bin" --tol 1e-5
  done

  # 2. 2-GPU ResNet-18 + MobileNetV2 DDP training + sample index sharding + DDP checkpoint resume
  local model
  for model in resnet18 mobilenetv2; do
    local idx_dir="${ARTIFACTS_DIR}/ddp_indices_${model}"
    "${BUILD_DIR}/infini_run" --nproc_per_node="${NPROC_DDP}" \
      "${BUILD_DIR}/cifar10" --mode=train --model="${model}" --device=cuda \
      --dataset="${DATASET_DIR}" --batch_size=128 --num_epoch=2 \
      --lr=0.1 --momentum=0.9 --weight_decay=5e-4 --lr_decay_style=cosine \
      --dump_indices_dir="${idx_dir}" \
      --save="${ARTIFACTS_DIR}/ckpt_ddp_${model}" --save_every_epoch=1 \
      --save_state_dict_bin="${ARTIFACTS_DIR}/ddp_${model}_uninterrupted.bin" \
      --metrics_jsonl="${ARTIFACTS_DIR}/ddp_${model}.jsonl"
    local rank_idx
    local index_files=()
    for ((rank_idx=0; rank_idx<NPROC_DDP; rank_idx++)); do
      index_files+=("${idx_dir}/rank_${rank_idx}_epoch_0.txt")
    done
    "${PYTHON_BIN}" "${SCRIPTS_DIR}/verify_alignment.py" ddp-indices \
      --files "${index_files[@]}" --total 50000
  done

  local ddp_ep1_dir
  local mid_dir="${ARTIFACTS_DIR}/ckpt_ddp_mid"
  local steps_per_epoch=$(( (50000 + NPROC_DDP * 128 - 1) / (NPROC_DDP * 128) ))
  printf -v ddp_ep1_dir '%s/ckpt_ddp_resnet18/iter_%07d' "${ARTIFACTS_DIR}" "${steps_per_epoch}"
  local stop_step=$(( 2 * steps_per_epoch - 1 ))
  local ddp_train=(
    "${BUILD_DIR}/infini_run" --nproc_per_node="${NPROC_DDP}"
    "${BUILD_DIR}/cifar10" --mode=train --model=resnet18 --device=cuda
    --dataset="${DATASET_DIR}" --batch_size=128 --num_epoch=2
    --lr=0.1 --momentum=0.9 --weight_decay=5e-4 --lr_decay_style=cosine
  )
  "${ddp_train[@]}" --load="${ddp_ep1_dir}" \
    --save_state_dict_bin="${ARTIFACTS_DIR}/ddp_resnet18_resumed.bin" \
    --metrics_jsonl="${ARTIFACTS_DIR}/ddp_resnet18_resumed.jsonl"
  "${PYTHON_BIN}" "${SCRIPTS_DIR}/verify_alignment.py" exact \
    --a "${ARTIFACTS_DIR}/ddp_resnet18_uninterrupted.bin" \
    --b "${ARTIFACTS_DIR}/ddp_resnet18_resumed.bin" --tol 0

  # Interrupt before the last batch, so a premature BN merge remains visible.
  "${ddp_train[@]}" --load="${ddp_ep1_dir}" --max_steps="${stop_step}" \
    --save="${mid_dir}" --save_every_epoch=1
  "${ddp_train[@]}" --load="${mid_dir}" \
    --save_state_dict_bin="${ARTIFACTS_DIR}/ddp_mid_resumed.bin"
  "${PYTHON_BIN}" "${SCRIPTS_DIR}/verify_alignment.py" exact \
    --a "${ARTIFACTS_DIR}/ddp_resnet18_uninterrupted.bin" \
    --b "${ARTIFACTS_DIR}/ddp_mid_resumed.bin" --tol 0

  # 3. 1-GPU vs 2-GPU DDP throughput scaling benchmark (32x32 & 224x224)
  local ddp_bench="${ARTIFACTS_DIR}/bench_ddp_scaling.jsonl"
  local dtype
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
  record_entry "stage" "ddp" "PASS" "0" ""
  CURRENT_STAGE=""
}

run_bench_pair() {
  local model="$1" dev="$2" dtype="$3" bs="$4" metrics="$5" tf32="${6:-0}"
  local bundle="${ARTIFACTS_DIR}/bench_inputs/${model}_${dtype}_bs${bs}_tf32${tf32}"
  local flags=(--export-bench-dir "$bundle" --metrics-jsonl "$metrics")
  if [[ "$dev" == cuda && ${#CUDA_REF_ARGS[@]} -gt 0 ]]; then flags+=("${CUDA_REF_ARGS[@]}"); fi
  if [[ "$tf32" == 1 ]]; then flags+=(--allow-tf32); fi
  "${PYTHON_BIN}" "${SCRIPTS_DIR}/benchmark_pytorch.py" --model "$model" \
    --device "$dev" --dtype "$dtype" --batch-size "$bs" --image-size 32 \
    --input-mode random --warmup-steps "$BENCH_WARMUP" --bench-steps "$BENCH_STEPS" \
    "${flags[@]}"
  INFINI_ALLOW_TF32="$tf32" "${BUILD_DIR}/cifar10" --mode=bench --model="$model" \
    --device="$dev" --dtype="$dtype" --batch_size="$bs" --image_size=32 \
    --bench_input_mode=random --warmup_steps="$BENCH_WARMUP" --bench_steps="$BENCH_STEPS" \
    --bench_ref_dir="$bundle" --metrics_jsonl="$metrics"
}

run_bench() {
  CURRENT_STAGE="bench"
  echo "=== [6/7] Performance Matrix (InfiniTrain vs PyTorch) ==="
  local dev="cpu"
  if [[ "${USE_CUDA}" == "ON" ]]; then
    dev="cuda"
  fi
  local out_jsonl="${ARTIFACTS_DIR}/bench_${dev}.jsonl"
  local tf32_jsonl="${ARTIFACTS_DIR}/bench_cuda_tf32.jsonl"
  local cudnn_bench_jsonl="${ARTIFACTS_DIR}/bench_cuda_cudnn_benchmark.jsonl"
  local pt_args=(--input-mode random --warmup-steps "$BENCH_WARMUP" --bench-steps "$BENCH_STEPS")
  export INFINI_ALLOW_TF32=0

  local model bs dtype
  for model in resnet18 mobilenetv2; do
    for bs in 32 64 128 256; do
      run_bench_pair "$model" "$dev" float32 "$bs" "$out_jsonl"
    done
    if [[ "${USE_CUDA}" == "ON" ]]; then
      for dtype in bfloat16 float16; do
        run_bench_pair "$model" cuda "$dtype" 128 "$out_jsonl"
      done
      run_bench_pair "$model" cuda float32 128 "$tf32_jsonl" 1
      for dtype in float32 bfloat16 float16; do
        "${PYTHON_BIN}" "${SCRIPTS_DIR}/benchmark_pytorch.py" --model "${model}" \
          --device cuda --dtype "${dtype}" --cudnn-benchmark --batch-size 128 \
          --image-size 32 "${pt_args[@]}" ${CUDA_REF_ARGS[@]+"${CUDA_REF_ARGS[@]}"} \
          --metrics-jsonl "${cudnn_bench_jsonl}"
      done
    fi
  done
  "${PYTHON_BIN}" "${SCRIPTS_DIR}/verify_bench_matrix.py" \
    "$ARTIFACTS_DIR" "$dev" "$BENCH_WARMUP" "$BENCH_STEPS"
  record_entry "stage" "bench" "PASS" "0" ""
  CURRENT_STAGE=""
}

run_lint() {
  CURRENT_STAGE="lint"
  echo "=== [7/7] Upstream CI Code Quality Checks (clang-format-16, black, clang-tidy-18, iwyu) ==="
  git ls-files --error-unmatch -- infini_train/src/kernels/cpu/conv2d.cc >/dev/null
  "${PYTHON_BIN}" scripts/clang_format_diff.py --all --check --clang-format clang-format-16
  git ls-files -z --others --exclude-standard -- infini_train example tests tools >"${ARTIFACTS_DIR}/untracked"
  while IFS= read -r -d '' path; do
    case "$path" in
      *.h|*.cc|*.cu|*.cuh) clang-format-16 --dry-run --Werror -style=file "$path" ;;
    esac
  done <"${ARTIFACTS_DIR}/untracked"
  "${PYTHON_BIN}" -m black --check scripts infini_train example
  "${PYTHON_BIN}" scripts/clang_tidy.py --all --jobs "${JOBS}" --build-dir build/lint-tidy \
    --load-plugin build/clang-tidy-plugin/InfiniTrainTidy.so
  "${PYTHON_BIN}" scripts/iwyu.py --all --jobs "${JOBS}" --build-dir build/lint-iwyu
  record_entry "stage" "lint" "PASS" "0" ""
  CURRENT_STAGE=""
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
    exit "${DEFERRED_EXIT}"
    ;;
  *)
    echo "Unknown --stage '${STAGE}'" >&2
    exit 2
    ;;
esac
