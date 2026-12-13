# CPU GPT-2 training parity

Run this offline check from the repository root with the normal C++ build
dependencies and submodules, Python 3.10+, NumPy and CPU-capable PyTorch.
No weights or dataset need to be downloaded. The driver is a CPU-only,
explicit build target; neither the default build nor CTest runs this check.

```sh
cmake -S . -B build/parity -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DUSE_OMP=OFF
cmake --build build/parity --target gpt2_cpu_parity
python3 scripts/gpt2_cpu_parity.py --binary build/parity/gpt2_cpu_parity \
  --output build/parity/run-01 --steps 200 --lr 0.015625
```

Choose a **new** output directory for each run. The default 200 steps at
learning rate 1/64 need about 170 MiB of output space. A shorter `--steps`
run is useful for a smoke test. A larger `--lr` such as 1/32 can expose
accumulated rounding differences; it is not the default pass criterion.

The script launches fresh InfiniTrain processes with
`INFINI_TRAIN_FORCE_CONTIGUOUS=0` and `1`. They train a two-layer, four-head
GPT-2 (width 64, vocabulary 64, tied input/output embeddings) using FP32 SGD
without momentum. Both see the same synthetic sequences (NumPy seed 59,
two rows of 33 tokens per step, shifted for next-token prediction). The
single-threaded PyTorch reference trains independently from the exported
initial weights. The C++ seed is 1729; the normal distribution can vary
between standard libraries, so compare the hashes in `summary.json`.

Exit code zero and `passed: true` in `summary.json` indicate success. Both
InfiniTrain runs must have byte-identical post-update weight trajectories.
Each is compared with PyTorch and the two are compared with one another.
The allowed absolute error is `atol + rtol * abs(reference)`:

| Quantity | atol | rtol |
| --- | ---: | ---: |
| Mean cross-entropy before each update | 1e-6 | 1e-5 |
| Each parameter's gradient norm at every step | 1e-7 | 1e-4 |
| First-step gradient elements and final weight elements | 1e-6 | 1e-4 |

The `replay` reference restarts each step at the preceding InfiniTrain
weights to isolate one-step differences. It must meet the same tolerances
against mode 0 and stay within 1e-6 absolute error after every update.
`swapped` reverses batch order in PyTorch and is diagnostic only.

For a failure, inspect `force0/driver.log` and `force1/driver.log` for the
selected modes and driver errors. For numerical differences, look up the
first failed step and worst parameter in `summary.json`, then compare the
run directories' `metrics.csv`, `first_grad/` and `final/` files. `tokens.bin`
and the InfiniTrain `initial/` and `weights.npy` files retain the inputs
and full post-update trajectories.
