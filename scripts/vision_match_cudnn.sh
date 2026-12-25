#!/usr/bin/env bash
# Run a validation command with the standalone NVIDIA cuDNN library used by
# the Python reference. Limit the library path change to this child process.
set -euo pipefail
if (( $# == 0 )); then
  echo "usage: $0 command [args...]" >&2
  exit 2
fi
bin=${CIFAR10_BIN:-./build/cifar10}
test -x "$bin" || { echo "Missing CIFAR10_BIN: $bin" >&2; exit 2; }
# Resolve the actual mapped library in a separate process, without importing
# a Python framework into the C++ training executable.
mapfile -t ref < <(python3 - <<'PY'
from pathlib import Path
import torch
if not torch.cuda.is_available() or not torch.backends.cudnn.is_available():
    raise RuntimeError("A CUDA PyTorch build and a GPU are required")
version = torch.backends.cudnn.version()
paths = {Path(line.split(maxsplit=5)[-1]).resolve()
         for line in Path("/proc/self/maps").read_text().splitlines()
         if "/libcudnn.so." in line}
if len(paths) != 1:
    raise RuntimeError(f"Expected one loaded cuDNN library, got {paths}")
print(paths.pop())
print(version)
PY
)
if (( ${#ref[@]} != 2 )); then
  echo "Unable to identify PyTorch's cuDNN runtime" >&2
  exit 2
fi
original=$(ldd "$bin" | awk '$1 ~ /^libcudnn\.so\./ {print $3}')
if [[ ! -f "$original" ]]; then
  echo "No dynamically linked cuDNN found in $bin" >&2
  exit 2
fi
libdir=$(dirname "${ref[0]}")
export LD_LIBRARY_PATH="$libdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
loaded=$(ldd "$bin" | awk '$1 ~ /^libcudnn\.so\./ {print $3}')
if [[ ! "$loaded" -ef "${ref[0]}" ]]; then
  echo "cuDNN mismatch: native $loaded, reference ${ref[0]}" >&2
  exit 2
fi
printf 'cuDNN version=%s original=%s matched=%s\n' "${ref[1]}" "$original" "$loaded" >&2
export NVIDIA_TF32_OVERRIDE=0 INFINITRAIN_ALLOW_TF32=0 INFINITRAIN_DETERMINISTIC=1
exec "$@"
