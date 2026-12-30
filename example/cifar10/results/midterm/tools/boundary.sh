#!/usr/bin/env bash
# Run from the configured InfiniTrain root. These are additional boundary checks.
set -euo pipefail
out=${1:?new output directory}
bin=${CIFAR_GPU_BUILD_DIR:-build/cuda}/cifar10
mkdir "$out"
export NCCL_DEBUG=WARN NCCL_DEBUG_FILE="$(cd "$out" && pwd)/nccl.%p.log"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NVIDIA_TF32_OVERRIDE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
checksum=(sha256sum)
if ! command -v sha256sum >/dev/null 2>&1; then checksum=(shasum -a 256); fi
"${checksum[@]}" "$bin" example/cifar10/scripts/{verify_cpu,torch_reference}.py "$0" > "$out/inputs.sha256"
for n in 256 512; do
  p="$out/memcheck-$n.log"
  timeout -k 20 300 compute-sanitizer --tool memcheck --error-exitcode 83 "$bin" \
    --mode=train --model=mobilenetv2 --device=cuda --amp=fp32 --world=1 --cuda_graph=false \
    --epochs=1 --batch="$n" --train_limit="$n" --test_limit=16 --seed=42 > "$p" 2>&1 || { tail -10 "$p";exit 1; }
  grep 'ERROR SUMMARY: 0 errors' "$p"
  grep '"event":"eval"' "$p"
done
status=0
example/cifar10/gpu.sh verify --threads 1 --suite models --model mobilenetv2 --extra-batches 256 512 \
  --output "$out/mobilenetv2.json" > "$out/boundary.log" 2>&1 || status=$?
echo "exit=$status" >> "$out/boundary.log"
tail -6 "$out/boundary.log"
# verify_cpu writes partial results after each case. A JSON file on disk
# cannot stand in for a successful exit and all expected cases.
if ((status != 0)); then exit "$status"; fi
python3 -B - "$out/mobilenetv2.json" <<'PY'
import json
import sys
from collections import Counter
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_bytes())
rows = report["metrics"]
expected = {f"mobilenetv2/b{b}/32": 478 for b in (8, 256, 512)}
if (
    report["device"] != "cuda"
    or report["failed"] != []
    or Counter(v["case"] for v in rows) != expected
    or len({(v["case"], v["tensor"]) for v in rows}) != sum(expected.values())
    or any(v["passed"] is not True for v in rows)
):
    raise SystemExit("Incomplete or failing MobileNetV2 CUDA boundary checks")
PY
