#!/usr/bin/env bash
# Run from the repository root. Both PyTorch and InfiniTrain run on the selected device.
set -euo pipefail
export NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export MKL_NUM_THREADS="$OMP_NUM_THREADS" OPENBLAS_NUM_THREADS=1 GLOG_logtostderr=1
device=${1:?expected cpu or cuda}
out=${2:?use a new directory for the reports}
weights=${3:?specify a weights directory for the references}
bin=${CIFAR10_BIN:-./build/cifar10}
p=scripts/pytorch_ref
case "$device" in
  cuda) backend=cudnn ;;
  cpu) backend=auto ;;
  *) exit 2 ;;
esac
test -x "$bin"
mkdir -p "$(dirname "$out")" "$weights"
mkdir "$out"
ref="$weights/goldens_models"
actual="$weights/actual_$(basename "$out")"
mkdir "$actual"
if [ ! -e "$ref" ]; then
  python3 "$p/gen_model_goldens.py" --seed 2026 --coverage-matrix --device "$device" --out-dir "$ref" > "$out/reference.log" 2>&1
fi
python3 - "$ref" "$device" > "$out/reference.json" <<'PY'
from pathlib import Path
import json, sys
from scripts.pytorch_ref.audit_goldens import inspect_bundle
rows = {}
for model in ("resnet18", "mobilenetv2"):
    base = Path(sys.argv[1]) / model
    for tag in ["init", "step1", "steps10"] + [
        f"matrix_bs{batch}_res{res}_{mode}"
        for batch in (1, 8, 128) for res in (32, 64) for mode in ("train", "eval")
    ]:
        arrays, metadata, info = inspect_bundle(base / tag)
        if metadata.get("reference_device") != sys.argv[2] or metadata.get("seed") != 2026:
            raise ValueError(f"Wrong reference device or seed at {base / tag}")
        rows[model + "/" + tag] = {**info, "metadata": metadata}
        del arrays
print(json.dumps(rows, indent=2, allow_nan=False))
PY
for model in resnet18 mobilenetv2; do
  "$bin" --mode=align --device="$device" --align_kind=models --conv_backend="$backend" \
    --model="$model" --goldens_dir="$ref/$model" --actuals_dir="$actual/$model" > "$out/$model.log" 2>&1
done
python3 "$p/check_matrix.py" --device "$device" --ref "$ref" --actual "$actual" --out "$out/matrix"
