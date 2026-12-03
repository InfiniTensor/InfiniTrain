# InfiniTrain Tensor View / Stride Architecture & Optimization Report

## 1. Overview

This document describes the PyTorch-style Tensor View / Stride subsystem implemented in InfiniTrain on branch `feat/tensor-view-stride`, enabling zero-copy view transformations, native stride-aware operators, zero-copy BLAS GEMM dispatch for transposed/strided matrices, end-to-end strided autograd & optimizer updates, and runtime stride/fallback diagnostics via `FeedbackManager`.

All framework modifications are self-contained inside `InfiniTrain` (`InfiniTrain-Backends` remains unmodified).

---

## 2. Storage / TensorImpl Architecture

Storage management and logical layout metadata are decoupled into two layers:

- **`StorageImpl`** (`infini_train/include/storage_impl.h`, `infini_train/src/storage_impl.cc`):
  - Owns raw contiguous device/host allocation via RAII (`Device` + `size_t` byte capacity) and a monotonically increasing `UniqueId()`.
  - Aliased by legacy `using TensorBuffer = StorageImpl;`.
- **`TensorImpl`** (`infini_train/include/tensor_impl.h`, `infini_train/src/tensor_impl.cc`):
  - Holds `std::shared_ptr<StorageImpl>`, `storage_offset_` (in elements), `sizes_`, `strides_`, `dtype_`, and cached `is_contiguous_`.
  - Centralizes layout computation and validation:
    - `ComputeContiguousStrides(sizes)`
    - `ComputeContiguous(sizes, strides)` (size-1 dimension stride indifference, matching PyTorch)
    - `InferViewShape(numel, target_shape)` (with single `-1` inference)
    - `ComputeViewStrides(old_sizes, old_strides, new_sizes)` (PyTorch `computeStride` contiguous-chunk merging)
    - `ComputeExpandSizesAndStrides(old_sizes, old_strides, target_sizes)` (`0`-stride broadcast semantics)
- **`Tensor`** (`infini_train/include/tensor.h`, `infini_train/src/tensor.cc`):
  - Thin handle holding `std::shared_ptr<TensorImpl> impl_`.
  - `DataPtr()` points to `storage_->DataPtr() + ByteOffset()`, allowing BLAS / contiguous kernels to consume offset views directly while keeping raw storage aligned.
  - Exposes `Strides()`, `StorageOffset()`, `Storage()`, `IsSameStorage()`, `IsContiguous()`, `Contiguous()`, and `AsStrided()`.
  - `Contiguous()` returns a zero-copy alias when `IsContiguous()` holds, and materializes a compact copy via `StridedCopy` (CPU & CUDA kernels in `src/kernels/{cpu,cuda}/strided_copy.{cc,cu}`) otherwise.

---

## 3. Zero-Copy View Operations & Semantics

Implemented in `infini_train/src/autograd/transform.cc` and `infini_train/src/tensor.cc`:

| Operation | Behavior & Semantics | Autograd Backward |
| :--- | :--- | :--- |
| `Slice` / `Narrow` | Adjusts `storage_offset` and dimension size/stride without copying | `SliceBackward` / `Fill(0)` + `StridedCopy` |
| `Transpose` / `Permute` | Swaps/permutes `sizes` & `strides` in O(rank) time | Inverse `Transpose` / `Permute` (zero-copy) |
| `View` | Zero-copy metadata transform via `ComputeViewStrides`; fails with `CHECK` error on incompatible non-contiguous strides | `grad_output->Reshape(input_dims)` |
| `Reshape` | Zero-copy via `ComputeViewStrides` when compatible; materializes `Contiguous()` copy + logs `FeedbackManager` fallback otherwise | `grad_output->Reshape(input_dims)` |
| `Expand` | Broadcasts singleton/leading dims using `stride = 0` | Broadcast dimension gradient accumulation via `Sum` reduction |
| `Split` / `Chunk` | Returns metadata views along `dim` with adjusted offsets (supports both fixed chunk size and `vector<int64_t>` split sizes) | Concatenates chunk gradients (`ConcatForward` / `Narrow->CopyFrom`) |
| `Squeeze` / `Unsqueeze` / `Flatten` | Delegated cleanly to zero-copy `View` / `Reshape` | Preserved through `View` / `Reshape` graph |

Transformer attention & RoPE paths (`causal_self_attention.cc`, `utils.cc`) were also updated to leverage vector-size `Split` (`Q/K/V`) and `Chunk` (RoPE half-split) so backward passes concatenate chunks directly instead of launching per-slice `Fill(0)` + `SliceBackward` + `AccumulateGrad` sequences.

---

## 4. Operator Stride Adaptation & GEMM Fast Path

### 4.1 Native Strided Operators (CPU & CUDA)

- **Elementwise Unary & Binary** (`src/kernels/cpu/elementwise.cc`, `src/kernels/cuda/elementwise.cu`):
  - Full arbitrary-stride indexing in CPU `UnaryForward/Backward` and `BinaryForward/Backward`.
  - CUDA fast path stays unchanged when all operands are contiguous and unbroadcast; otherwise uses by-value `UnaryStridedMeta` / `BroadcastMeta` (up to 8 dims) with separate `b_strides`, `b_out_strides`, `a_strides`, `grad_strides` so non-contiguous inputs, broadcasts, and reductions are all handled cleanly in one pass.
- **Cast & Fill** (`src/kernels/{cpu,cuda}/{cast,fill}.{cc,cu}`):
  - Fast linear path for contiguous tensors; strided offset path via `LinearToStridedOffset` / `LinearToStridedOffsetCUDA` for non-contiguous views (while respecting shared-storage aliasing on `Fill`).
- **Reduction** (`Mean`, `Sum`, `Max`, `Min` in `src/kernels/{cpu,cuda}/reduction.{cc,cu}`):
  - Supports arbitrary non-contiguous forward inputs and non-contiguous `grad_output`/`input`/`reduced` in backward.
- **LayerNorm & RMSNorm** (`src/kernels/{cpu,cuda}/layernorm.{cc,cu}`, `src/nn/modules/normalization.cc`):
  - Explicit 3D/1D stride support (`in_s0/s1/s2`, `g_s0/s1/s2`, `w_s`, `b_s`, `mean`/`rstd` strides) in CPU and CUDA LayerNorm forward/backward kernels; `RMSNorm` benefits automatically via `Pow`, `Mean`, `Rsqrt`, and `Mul`.

### 4.2 Zero-Copy GEMM Helper (CUDA & PrivateUse1/MACA)

`infini_train/include/core/gemm_stride_helper.h` and `infini_train/src/core/gemm_stride_helper.cc` unify strided/transposed BLAS dispatch across `MatmulForward`, `MatmulBackwardInput`, `MatmulBackwardOther`, `LinearForward`, `LinearBackwardInput`, and `LinearBackwardWeight`:

- Analyzes unit inner stride along rows (`mem_transposed = true`, col-major leading dim `ld >= rows`) or columns (`mem_transposed = false`, `ld >= cols`), zero-copy size-1 dimensions, and uniform/zero batch strides (`batch_stride`).
- Maps row-major $C = \mathrm{op}_L(L) \cdot \mathrm{op}_R(R)$ to column-major `GemmParams` flags `trans_a = (R.mem_transposed != want_R_trans)` and `trans_b = (L.mem_transposed != want_L_trans)`.
- Enables `q->Matmul(k->Transpose(-2, -1))` (and its backward passes) and sliced/transposed `Linear` layers to execute directly via `{device, "Gemm"}` with zero intermediate copies on **both CUDA and MetaX MACA (`PrivateUse1`)**.
- Non-uniform batch strides or zero inner strides cleanly fall back via `FeedbackManager::EnsureContiguous`.

### 4.3 Unadapted Operators, Optimizer & Communication Guards

- Unadapted kernels (`Activations`, `Softmax`, `CrossEntropy`, `Gather`, `Scatter`, `ScatterAdd`, `Embedding`, `Outer`, `TopK`, `Tril`, `Triu`, `Mask`, `RepeatInterleave`, `NoOp`, `MoE` scatter) and `PrivateUse1` elementwise/reduction/normalization dispatches guard inputs with `FeedbackManager::EnsureContiguous`.
- **Autograd & Optimizer Closed Loop**: `AccumulateGrad` (`autograd/accumulate.cc`), multi-branch `Function::BackwardPartial` (`autograd/function.cc`), `SGD::Step` / `Adam::Step` (`optimizer.cc`), and collective communication calls (`autograd/comm.cc`, `autograd/function_hook.cc`) enforce contiguous layouts before in-place kernel accumulation or NCCL/MCCL collectives.

---

## 5. Feedback & Legacy Fallback Mechanism

`FeedbackManager` (`infini_train/include/feedback.h`, `infini_train/src/feedback.cc`) tracks per-`(op_name, device, status, reason, role)` aggregates:

- Statuses: `kMetadataZeroCopy`, `kNativeSupported`, `kGemmTransposedOrStrided`, `kFallbackContiguous`, `kLegacyKernelFallback`.
- Fallback reasons: `kKernelNotStrideAware`, `kBackendUnsupportedLayout`, `kBroadcastOrZeroStrideUnsupported`, `kNonUniformBatchStride`, `kRankOrDimExceedsKernelLimit`, `kCommunicationRequiresContiguous`, `kForcedLegacyFallback`.
- Runtime controls:
  - `INFINITRAIN_FEEDBACK_VERBOSE=1` for per-event trace logging.
  - `INFINITRAIN_FORCE_LEGACY_VIEW=1` (or `SetOpForceLegacyFallback`) to compare or revert to pre-View kernel behavior.
  - `INFINITRAIN_FEEDBACK_REPORT_PATH=<path>` to dump summary tables on exit.

---

## 6. Verification & Benchmark Status

### 6.1 Unit & Integration Tests (Verified on C500 + CPU)

- New suite `tests/tensor/test_tensor_view.cc` covers:
  - `StorageAndStrideMetadata`, `ZeroCopyViewsNarrowChunkSplitExpandAndErrors` (including `EXPECT_DEATH` on invalid `View`),
  - `SharedStorageAliasingAndInPlaceFillCopy`, `StridedElementwiseReductionCastAndLayerNormAutograd`,
  - `StridedMatmulLinearAndGemmFastPath` (including bias & bias-free Linear GEMM fast path),
  - `MultiBranchNonContiguousAccumulateAndAdamStep`, `FeedbackFallbackAndLegacyToggle`.
- Full CTest run after Milestone 4 changes (`ctest --output-on-failure` on C500 server):
  - **`326 / 326` tests passed (0 failed)** across CPU (`317`) and MACA (`9` test targets, `27` cases in `test_tensor_maca`).

### 6.2 Baseline vs Post-Optimization LLaMA-3.2-1B Benchmark

- **Hardware / Workload**: MetaX C500 (64 GB), `Llama-3.2-1B`, `BF16`, `BS=80`, `Seq=64`.
- **Baseline (pre-optimization, `traces/baseline/`)**:
  - Release step latency (Steps 2–5): `936.02 – 937.54 ms/step` (`5461 – 5470 tok/s`).
  - Peak memory: `35793 MB` used / `37184 MB` reserved.
  - `PROFILE_MODE=1` Step 1 data-movement hotspots (`llama3.report.rank0`):
    - `SliceBackward`: 112 calls (`96.39 ms`, `9.58%`)
    - `TransposeForward`: 80 calls (`36.00 ms`, `3.58%`)
    - `TransposeBackward`: 80 calls (`35.78 ms`, `3.56%`)
    - `SliceForward`: 145 calls (`33.30 ms`, `3.31%`)
    - `RepeatInterleaveFwd/Bwd`: 64 calls (`12.47 ms`)
    - `NoOpFwd/Bwd`: 561 calls (`3.69 ms` device / `10.23 ms` host)
- **Post-optimization**: Pending final Release + `PROFILE_MODE=1` trace capture & PyTorch numerical parity script run on C500 (paused at user request).
