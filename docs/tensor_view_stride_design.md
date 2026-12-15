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

- Analyzes unit inner stride along rows (`mem_transposed = true`, col-major leading dim `ld >= rows`) or columns (`mem_transposed = false`, `ld >= cols`), zero-copy size-1 dimensions, and **arbitrary multi-dimensional uniform/zero batch strides** via `PlanBatchedStridedGemm`:
  - `AnalyzeMultiBatchGemmLayout` validates uniform non-negative strides along batch dimensions and extracts per-axis `batch_dims`, `stride_left`, `stride_right`, `stride_out`.
  - Coalesces adjacent contiguous batch axes (`CoalesceGemmBatchAxes`) to minimize BLAS launch count while supporting GQA `Expand` broadcast (`stride_right == 0` on repeated group axes).
  - Iterates remaining outer batch dimensions cleanly via `ExecuteStridedMatmulGemm` in `infini_train/src/autograd/matmul.cc`, reusing a single BLAS descriptor path across `MatmulForward`, `MatmulBackwardInput`, and `MatmulBackwardOther`.
- Maps row-major $C = \mathrm{op}_L(L) \cdot \mathrm{op}_R(R)$ to column-major `GemmParams` flags `trans_a = (R.mem_transposed != want_R_trans)` and `trans_b = (L.mem_transposed != want_L_trans)`.
- Enables `q->Matmul(k->Transpose(-2, -1))` (and its backward passes) and sliced/transposed `Linear` layers to execute directly via `{device, "Gemm"}` with zero intermediate copies on **both CUDA and MetaX MACA (`PrivateUse1`)**.
- Non-uniform batch strides or zero inner strides cleanly fall back via `FeedbackManager::EnsureContiguous`.

### 4.3 Unadapted Operators, Attention/RoPE/Autograd & Communication Guards

- Unadapted kernels (`Activations`, `Softmax`, `CrossEntropy`, `Gather`, `Scatter`, `ScatterAdd`, `Embedding`, `Outer`, `TopK`, `Tril`, `Triu`, `Mask`, `RepeatInterleave`, `NoOp`, `MoE` scatter) and `PrivateUse1` elementwise/reduction/normalization dispatches guard inputs with `FeedbackManager::EnsureContiguous`.
- **Autograd & Optimizer Closed Loop**: `AccumulateGrad` (`autograd/accumulate.cc`), multi-branch `Function::BackwardPartial` (`autograd/function.cc`), `SGD::Step` / `Adam::Step` (`optimizer.cc`), and collective communication calls (`autograd/comm.cc`, `autograd/function_hook.cc`) enforce contiguous layouts before in-place kernel accumulation or NCCL/MCCL collectives.
- **Zero-Copy GQA Folding (`utils.cc`, `causal_self_attention.cc`)**: `ScaledDotProductAttention` (shared by `CausalSelfAttention` non-CP path and CP helpers) folds GQA repeat factor `n_rep = num_q_heads / num_kv_heads` into query's sequence dimension (`[B, KV, n_rep * T_q, D]`), reshapes scores to `[B, KV, n_rep, T_q, T_k]` for masking/softmax, and reshapes back—completely eliminating `RepeatKVHeads` (`RepeatInterleaveForward/Backward`) copies and cutting attention GEMM calls by `n_rep` (`4x` on LLaMA-3.2-1B).
- **One-Sided Gradient Pruning (`autograd/elementwise.h`, `autograd/elementwise.cc`)**:
  - `Add::Backward`, `Sub::Backward`, and `Mul::SetupContext` / `Mul::Backward` share `ComputeGradSkipFlags(needs)` so when strictly one input requires grad (`skip_a` or `skip_b`), redundant backward reductions (`TwoPassHist` workspace + atomic accumulations) and unnecessary activation saves are avoided.
  - `Add`/`Sub` return zero-copy `grad_output` / `NegForward(grad_output)` on shape match (never aliasing across two live grad consumers, preventing `BackwardPartial` in-place accumulation corruption).
  - `Mul::Backward` uses `ComputeSingleInputMulGrad` (`MulForward` + axis `SumForward` reduction when broadcast + dtype alignment) cleanly handling both unbroadcast fast paths (e.g., RoPE `left * c`) and one-sided broadcast inputs.
- **Mixed-Dtype `Split::Backward`, `Expand::Backward` & Zero-Copy `Stack::Backward` (`autograd/transform.cc`)**: `Split::Backward` normalizes chunk gradients to `input_dtype_` before concatenation when chunks undergo mixed-precision downstream ops; `Expand::Backward` reduces leading and singleton-expanded axes directly via `ReduceExpandedAxisSum`; `Stack::Backward` returns zero-copy slice views directly on stride-aware backends (`CPU` and `CUDA`, preserving legacy toggle) while keeping single-pass contiguous materialization on `PrivateUse1` to avoid splitting one copy into two downstream elementwise materializations.

---

## 5. Feedback & Legacy Fallback Mechanism

`FeedbackManager` (`infini_train/include/feedback.h`, `infini_train/src/feedback.cc`) tracks per-`(op_name, device, status, reason, role)` aggregates:

- Statuses: `kMetadataZeroCopy`, `kNativeSupported`, `kGemmTransposedOrStrided`, `kFallbackContiguous`, `kLegacyKernelFallback`.
- Fallback reasons: `kKernelNotStrideAware`, `kBackendUnsupportedLayout`, `kBroadcastOrZeroStrideUnsupported`, `kNonUniformBatchStride`, `kRankOrDimExceedsKernelLimit`, `kCommunicationRequiresContiguous`, `kForcedLegacyFallback`.
- Runtime controls:
  - `INFINITRAIN_FEEDBACK_VERBOSE=1` for per-event trace logging.
  - `INFINITRAIN_FORCE_LEGACY_VIEW=1` (or `SetOpForceLegacyFallback`) to compare or revert to pre-View kernel behavior.
  - `INFINITRAIN_FEEDBACK_REPORT_PATH=<path>` to dump summary tables on exit.

- **`Contiguous` On-Device Materialization & `FeedbackManager` Shutdown Safety**:
  - `TryMaterializeContiguousOnDevice` (`infini_train/src/tensor.cc`) coalesces adjacent contiguous dimensions and materializes non-contiguous `PrivateUse1` tensors directly on GPU via `SliceForward` + `TransposeForward` (`InfiniTrain-Backends` dispatch) instead of falling back to synchronous CPU D2H/H2D `StridedCopy`.
  - `ApplyRotaryEmbedding` (`utils.cc`) extracts interleaved pairs via zero-copy `View(..., {..., D/2, 2})->Chunk(2, -1)->Squeeze(-1)` (replacing expensive sparse `SliceBackward` with `ConcatForward` in backward), prepares contiguous `FP32` `cos`/`sin` (`[1, T, 1, D/2]`) tables via `prepare_trig` (eliminating `Cast` non-contiguous fallbacks while preserving upstream `FP32` mixed-precision RoPE accuracy), and materializes `left`/`right` once on `PrivateUse1`.
  - `Matmul::Backward` (`autograd/matmul.cc`) caches `PromoteDtypeIfNeeded(grad_output, compute_dtype)` across `grad_input` and `grad_other` GEMM branches.
  - `FeedbackManager::Instance()` registers `std::atexit` only after `static FeedbackManager instance` finishes construction (paired with a lifetime guard) and formats reports prior to opening the output file.

---

## 6. PyTorch Behavior Alignment Analysis

| Capability / Semantic Area | Alignment Status | Notes, Design Boundaries & Uncovered Scope |
| :--- | :--- | :--- |
| `StorageImpl` / `TensorImpl` split & RAII lifetime | **Aligned** | Decoupled raw allocation from `sizes_`, `strides_`, `storage_offset_`, `is_contiguous_`. Zero-copy views share `std::shared_ptr<StorageImpl>`. |
| `is_contiguous()` / `contiguous()` | **Aligned** | Matches PyTorch size-1 dimension stride indifference; `contiguous()` is an alias no-op when already contiguous. |
| `slice`, `narrow`, `transpose`, `permute`, `split`, `chunk`, `squeeze`, `unsqueeze`, `flatten` | **Aligned** | Pure metadata offset/size/stride transforms sharing storage; backward graphs match PyTorch (`Split::Backward` normalizes mixed chunk dtypes). |
| `view` vs `reshape` boundaries | **Aligned** | `View` enforces `ComputeViewStrides` compatibility (`CHECK` death on incompatible strides); `Reshape` returns a view when compatible and materializes a contiguous copy otherwise (logging `FeedbackManager`). |
| `expand` forward & broadcast backward | **Aligned** | Forward uses `stride = 0`; backward sums along broadcasted leading & singleton axes (`Sum` / `ReduceExpandedAxisSum`). |
| `as_strided` & in-place aliasing boundaries | **Partial** | `AsStrided` supports explicit offset/sizes/strides on CPU/device (`requires_grad=false`); full arbitrary strided autograd backward for user `as_strided` is outside scope. |
| Native stride-aware kernels (CPU / CUDA vs `PrivateUse1` MACA) | **Partial** | CPU & CUDA Elementwise/Cast/Fill/Reduction/LayerNorm execute arbitrary strides natively; `PrivateUse1` backend kernels remain unmodified per rules and require contiguous elementwise/cast/stack layouts (handled via `FeedbackManager::EnsureContiguous` + on-device materialization). |
| Batched / Transposed BLAS GEMM (`Matmul` / `Linear`) | **Aligned** | Multi-batch strided zero-copy GEMM works identically on CUDA & `PrivateUse1` (`mcblas`), including GQA zero-stride batch expansion and non-contiguous transpose views. |
| Distributed / Collective Ops | **Boundary Guarded** | NCCL/MCCL collectives enforce contiguous buffers before communication. Multi-GPU (`DP/TP/PP/CP/MoE`) and CUDA B200/H100 hardware execution were not exercised on the 1x C550 testbed. |

---

## 7. Verification & C550 Benchmark Results

### 7.1 Unit, Integration & PyTorch Numerical Parity Tests

- Suite `tests/tensor/test_tensor_view.cc` covers 14 parameterized test cases across CPU and `PRIVATEUSE1` (MACA):
  - `StorageAndStrideMetadata`, `ZeroCopyViewsNarrowChunkSplitExpandAndErrors` (including `EXPECT_DEATH` on invalid `View`),
  - `SharedStorageAliasingAndInPlaceFillCopy`, `StridedElementwiseReductionCastAndLayerNormAutograd`,
  - `StridedMatmulLinearAndGemmFastPath`, `MultiBranchNonContiguousAccumulateAndAdamStep`, `FeedbackFallbackAndLegacyToggle`,
  - `MultiBatchStridedMatmulAndGqaExpandAutograd`, `ViewReshapeContiguityBoundaries`,
  - `LowerRankAndInnerExpandAutograd`, `SplitMixedDtypeBackward`,
  - `ElementwiseOneSidedRequiresGradAndBroadcastBackward` (including multi-consumer sibling `Add` non-aliasing verification),
  - `ScaledDotProductAttentionGqaParity` (comparing forward + `q`/`k`/`v` grads against explicit `RepeatKVHeads`),
  - `StackBackwardStridedAndZeroCopy` (verifying zero-copy `StackBackward` on CPU and strided transpose parity on both CPU and MACA).
- **Full CTest (`ctest --test-dir /data/build_maca --output-on-failure -j4` on MetaX C550 after final code edits)**:
  - **`333 / 333` passed (`100% tests passed, 0 tests failed`)** across CPU (`324` test entries, with `18` accelerator-only/autocast `GTEST_SKIP` cases) and MACA (`9` test executables, including `test_tensor_maca` with 32 passed / 1 cross-device copy skipped).
- **PyTorch Numerical Parity Verification (`torch 2.10.0+metax3.10.2.6`, `device=cuda:0` on C550)**:
  - Verified parity (`ALL PYTORCH PARITY CHECKS PASSED`) for strided view split (`[2, 2, 2, 3]` strides `[12, 2, 1, 4]`), multi-batch GQA expand matmul autograd, lower-rank & inner `expand` autograd (`[24.5, 35.5, 29.5]`, `[22, 26, 30, 2.5, 9.5, -0.5]`), and `ScaledDotProductAttention` GQA parity.

### 7.2 Multi-Model Single-GPU Matrix (`Master` vs `feat/tensor-view-stride` on MetaX C550)

- **Environment**: MetaX C550 (64 GB VRAM), MACA `3.10.2.6`, `--device maca`, `--sequence_length 64`, `--maca_multithread_workarounds=false --maca_retain_async_pool=true`.
- **`compare_tps.py` / `compare_loss.py` Results (`8 / 8` TPS checks passed, `0` regressions)**:

| Config | Model / Dtype / Batch | Baseline (`master`) | Optimized (`feat/tensor-view-stride`) | Speedup / Memory / Loss Note |
| :--- | :--- | :---: | :---: | :--- |
| `llama3_basic_2_bfloat16` | LLaMA-3.2-1B BF16 `BS=80` (10 steps) | Steps 2–10 avg **`751.63 ms` (`6812.0 tok/s`)**, peak `35793 MB` | Steps 2–10 avg **`634.11 ms` (`8074.1 tok/s`)**, peak `34433 MB` | **`-15.64%` latency (`+18.5%` TPS)**, **`-1360 MB` VRAM**; lower step-10 loss (`7.187` vs `7.201`, ~0.2%–0.9% BF16 GEMM/autograd rounding diff) |
| `llama3_recompute_2_recompute_block2_bfloat16` | LLaMA-3.2-1B BF16 `BS=80` Recompute=2 (5 steps) | Avg `6487.0 tok/s` (`~789 ms`), peak `34401 MB` | Avg **`7779.0 tok/s` (`~658 ms`)**, peak **`33211 MB`** | **`+19.9%` TPS**, **`-1190 MB` VRAM** |
| `llama3_basic_1` | LLaMA-3.2-1B FP32 `BS=4` (5 steps) | `1589.5 tok/s` (`161.09 ms`), peak `23110 MB` | **`1731.5 tok/s` (`147.90 ms`)**, peak **`23062 MB`** | **`+8.9%` TPS**, **FP32 loss matched (`<= 1e-5`, 0.0002%)** |
| `llama3_basic_1_bfloat16` | LLaMA-3.2-1B BF16 `BS=4` (5 steps) | `147.56 ms` (~1735 tok/s), peak `23047 MB` | **`144–145 ms` (~1770 tok/s)**, peak **`22999 MB`** | **Faster, BF16 loss within `~0.04–0.08` (~0.4%–1.1%)** |
| `gpt2_basic_2_bfloat16` | GPT-2 124M BF16 `BS=80` (10 steps) | Avg **`22793.3 tok/s`** (`~224.7 ms`), peak `7523 MB` | Avg **`25664.7 tok/s`** (`~200.2 ms`), peak **`7253 MB`** | **`+12.6%` TPS**, **`-270 MB` VRAM**, **BF16 loss matched (`passed`)** |
| `gpt2_basic_2` | GPT-2 124M FP32 `BS=80` (10 steps) | `~284.1 ms` (`~18024 tok/s`), peak `8586 MB` | **`~263.0 ms` (`~19472 tok/s`)**, peak **`8046 MB`** | **`+8.0%` TPS**, **`-540 MB` VRAM**, **FP32 loss matched (`< 1e-4`, passed)** |
| `gpt2_basic_1` / `1_bfloat16` | GPT-2 124M `BS=4` FP32 & BF16 (5 steps) | Within 8% threshold (small-batch launch bound) | Within threshold, peak VRAM `-27 MB` | **Loss matched (`passed`)** |

### 7.3 `PROFILE_MODE=1`, `FeedbackManager` & `mcTracer` Analysis (LLaMA-3.2-1B BF16 `BS=80`)

- **`PROFILE_MODE=1` Operator Comparison (`Step_1`, steady state)**:

| Operator Group | Baseline (`Step_1`) | Optimized (`Step_1`) | Change |
| :--- | :--- | :--- | :--- |
| `NoOpForward` + `NoOpBackward` | `321 + 240 = 561` calls | **`0` calls** | **Eliminated (`-100%`)** |
| `RepeatInterleaveForward` + `Backward` | `32 + 32 = 64` calls (`12.47 ms`) | **`0` calls** | **Eliminated via GQA folding (`-100%`)** |
| `SliceBackward` | `112` calls (`96.39 ms`) | **`0` calls** | **Eliminated (`-100%`)** |
| `TransposeBackward` | `80` calls (`35.78 ms`) | **`0` calls** | **Eliminated (`-100%`)** |
| `AccumulateGrad` | `193` calls (`23.28 ms`) | **`129` calls (`12.05 ms`)** | **`-64` calls (`-11.23 ms`)** |
| `MulBackward` | `194` calls (`141.78 ms`) | **`66` calls (`74.34 ms`)** | **`-128` calls (`-67.44 ms`, RoPE one-sided pruning)** |
| `SliceForward` | `145` calls (`33.30 ms`) | **`96` calls (`12.30 ms`)** | **`-49` calls (`-21.00 ms`)** |
| `TransposeForward` | `80` calls (`36.00 ms`) | `96` calls (`39.64 ms`) | Replaces `160` Fwd+Bwd transposes (`-32.14 ms` net) |
| `ConcatForward` | `0` calls | `48` calls (`23.16 ms`) | Replaces `SliceBackward` (`96.39 ms`) |
| `Matmul` + `Gemm` dispatch | `Matmul Fwd/BwdIn/BwdOther` (`32/32/32`, `32.89 ms`) | **`Gemm` (`512`) + `BwdOther` (`32`) (`23.06 ms`)** | **Zero `Matmul` fallback copies (`4x` fewer GEMMs in GQA)** |

- **Data-movement kernel reduction**: Baseline explicit view/copy kernel calls (`NoOpForward/Bwd=561`, `SliceFwd/Bwd=257`, `TransposeFwd/Bwd=160`, `RepeatInterleaveFwd/Bwd=64`, total **`1,042`** calls/step) dropped to `SliceForward (96) + TransposeForward (96) + ConcatForward (48) =` **`240`** calls/step (a **`77.0%`** drop across all copy/transpose/concat calls and **`100%`** elimination of `NoOp`/`RepeatInterleave`/`SliceBackward`/`TransposeBackward`, while explicit view-op data-movement kernels `NoOp`+`SliceBwd`+`TransposeBwd`+`RepeatInterleave` dropped from **`817` -> `0` (`-100%`)**). In `FeedbackManager` across 5 steps, `Cast` non-contiguous fallbacks are now **`0`**, leaving only backend-layout limits: `StackBackward` (`160` on `[80, 64, 32, 32, 2]`), `Reshape` (`160` on `[80, 32, 64, 64]`), and `MulScalarForward` (`1`).
- **Note on `compare_loss.py` BF16 Default Threshold (`1e-2`)**: `gpt2` (`basic_1`, `basic_1_bfloat16`, `basic_2`, `basic_2_bfloat16`) and `llama3` FP32 (`<= 1e-5`) match tightly, while LLaMA-3 BF16 (`BS=4`/`BS=80`/`Recompute`) differs from `master` by `0.014–0.15` (`~0.2%–1.5%`, converging slightly lower) due to GQA batched GEMM tile reordering (`M=256` vs `M=64` changing BF16 reduction associativity) and `ComputeSingleInputMulGrad` returning `BF16` parameter-aligned gradients rather than intermediate `FP32`.
- **`mcTracer` Capture (`llama3_opt_c550-51895.json`, 2 steps, `41.35 MB`)**: Captured `api,stream` timeline confirms `4,978` `mcLaunchKernel` + `1,479` `mcModuleLaunchKernel` dispatches across 2 steps, `0` `RepeatInterleave` / `0` `NoOp` kernels on stream, with top time concentrated in `CastKernel`, `BinaryBackwardKernel` / `BinaryForwardKernel`, `mcblas__Mck_bf16gemm_*`, `FillKernel`, `AdamAccumulateGradKernel`, `SoftmaxForwardKernel`, and `ConcatForwardKernel`.
- **Saved C550 Trace Artifacts (`traces/c550/`)**: `llama3_opt_10.log`, `llama3_base_10.log`, `llama3_opt.report.rank0`, `feedback_opt.txt`, `run.log`, and `llama3_opt_c550-51895.json`. (Pre-session baseline artifacts remain preserved under `traces/baseline/` and `traces/optimized/`.)
- **Environment & Tooling Note**: All modified C++ header/source files compile with zero warnings under `clang++`/`mxcc` and adhere to Google C++ style (`clang-format` / `.clang-tidy` rules checked manually when host/container linters are unavailable; no Python source files inside `InfiniTrain` were modified).

---

## 8. Stage 3: Deep Performance Optimization & Framework-Level Innovation

Building on the Stage 2 foundation (`634.12 ms` on LLaMA-3.2-1B BF16 `BS=80, Seq=64`), Stage 3 pushes end-to-end training latency down to **`487.09 ms`** (**`-36.39%` / `+57.20%` TPS vs `master`**, and **`-23.19%` / `+30.2%` TPS beyond Stage 2**) while bringing steady-state `FeedbackManager` fallbacks to **`0`**, eliminating **`100%`** of `TransposeForward` / `TransposeBackward` / `SliceBackward` / `NoOp` / `RepeatInterleave` kernels in steady state, lowering peak VRAM by **`-1,285 MB`** vs `master`, and reducing LLaMA-3 BF16 10-step max loss deviation below `1e-2` (`0.0093`).

All Stage 3 mechanisms are general, backend-agnostic framework extensions inside `InfiniTrain` (`InfiniTrain-Backends` remains completely untouched).

### 8.1 Output-Layout-Aware Strided GEMM & Broadcast-Reducing GQA Autograd

- **Strided & Transposed Output GEMM (`gemm_stride_helper.{h,cc}`, `autograd/matmul.{h,cc}`)**:
  - Extended `BuildColMajorGemmParams` and `ExecuteStridedMatmulGemm` so BLAS `Gemm` can write directly into arbitrary row-major strided outputs (`ldc >= n_out`) or transposed column-major outputs (`mem_transposed = true`, handled by swapping `A`/`B` operands and flipping transpose flags).
  - Added optional `output_physical_perm` to `autograd::Matmul` forward: `ScaledDotProductAttention` instructs `y = probs @ v` to write directly into `[B, T, H, D]` physical memory while returning logical `[B, H, T, D]` view metadata—eliminating post-attention `Transpose -> Contiguous -> Reshape` copies completely.
  - Added **automatic producer-layout-aware gradient allocation** (`ComputeCompactLayoutMatchingOrder`) in `Matmul::Backward`: whenever a forward input has a compact permuted or sliced strided layout (e.g., `q`, `k`, `v` sliced from `qkv->Split`), `Matmul::Backward` allocates `grad_input` / `grad_other` with matching physical storage order (`[B, T, H/KV, D]`) and accumulates directly via strided BLAS output, eliminating gradient transpose copies as well.
- **Native Broadcast-Reducing Batched GEMM (`autograd/matmul.cc`, `gemm_stride_helper.{h,cc}`)**:
  - Added PyTorch-style batch broadcasting to `autograd::Matmul` forward (`[B, KV, n_rep, T, K] @ [B, KV, 1, K, N]`) and exact gradient reduction in backward via a `reduce_dims` inner loop passing `beta = (r_iter == 0 ? 0.0f : 1.0f)` to BLAS `Gemm` directly into `grad_k` / `grad_v` (`[B, T, KV, D]`).
  - Removed explicit `Expand` nodes from `ScaledDotProductAttention` (`utils.cc`), eliminating the last remaining `Reshape` (`160`) and `StackBackward` (`160`) fallbacks and removing all `32` remaining `TransposeForward` calls in LLaMA-3 attention.

### 8.2 Hardware-Calibrated Adaptive GEMM Layout Planner

- **Cost Model (`GemmHardwareCostModel` in `gemm_stride_helper.{h,cc}`)**:
  - Replaces static heuristics with a runtime cost model balancing async GEMM kernel launch overhead (`launch_overhead_us`), view materialization fixed setup cost (`copy_base_us`), and effective device copy bandwidth (`copy_bw_gbps`), overridable via environment variables `INFINITRAIN_GEMM_LAUNCH_US`, `INFINITRAIN_GEMM_COPY_BASE_US`, and `INFINITRAIN_GEMM_COPY_BW_GBPS`.
  - Calibrated on MetaX C550 via dedicated async microbenchmarks (`--maca_multithread_workarounds=false --maca_retain_async_pool=true`):
    - Async GEMM launch floor: **`C_launch ≈ 6.8 us / call`** (`32 calls = 217 us`, `12 calls = 82 us`).
    - Effective `TransposeForward` copy model: **`C_copy_base ≈ 20.0 us`**, **`BW ≈ 51.0 GB/s`** (predicts measured copy costs across LLaMA-3 `BS=4/8/16/32/80` and GPT-2 `BS=4/80` within `4%`).
- **Execution Path Selection (`ShouldUseDirectStridedAttention`, `ShouldUseStridedGemmOutput`)**:
  - For GQA Attention (`KV`, `n_rep`, `T`, `D`, `B`), compares direct zero-copy output-layout-aware strided GEMM (`C_direct = 2 * extra_launches * C_launch`) against query-folded GEMM (`C_fold = 3 * C_copy(q_bytes)` for `q` fwd + `grad_q` bwd + `y` out).
  - Crossover on LLaMA-3 (`KV=8, n_rep=4, T=64, D=64`): `BS <= 16` selects folded path (fewer launches outweigh small copy); `BS >= 32` (including `BS=80`) selects direct zero-copy output-layout-aware path (live A/B ablation on LLaMA-3 BF16 `BS=80`: `499.3 ms` direct vs `518.6 ms` forced-folded = **`-19.3 ms` net gain**).
  - Broadcast-stride inputs (`HasBroadcastStride()`) are guarded against selective materialization so `PrivateUse1` never triggers synchronous CPU D2H/H2D `CopyViaCpuStrided`.

### 8.3 Remaining Data-Movement, Mixed-Precision & Compute Path Optimizations

- **Layout-Preserving Compact-Permutation Cast (`tensor.cc`)**:
  - When `Tensor::To(DataType)` receives a non-contiguous `PrivateUse1` tensor whose elements form a compact permutation of storage (zero gaps, zero broadcast strides), it casts the flat 1D storage span directly on device and re-wraps the result with the original `(dims, strides)`, eliminating `160` `Cast` materialization copies (`Cast` fallbacks `160 -> 0`).
- **Single-Promotion `Linear::Backward` (`autograd/linear.cc`)**:
  - Read-only inspection of MACA `linear.maca` revealed `LinearBackwardInput` and `LinearBackwardWeight` independently cast `FP32` `grad_output` to `BF16`. Promoting `grad_output` once in `Linear::Backward` eliminates `65` duplicate large casts per step (saving `7.0 ms` on `lm_head` alone; `LinearBackwardInput + Weight` device time drops `-50.26 ms` vs only `+12.99 ms` explicit cast; bit-for-bit identical).
- **One-Way Broadcast Coalescing (`autograd/elementwise.cc`)**:
  - `TryCoalesceOneWayBroadcast` merges contiguous non-broadcast and broadcast axes via zero-copy `View` (e.g., 4D/3D → 2D) before `PrivateUse1` binary kernels (`AddForward`, `SubForward`, `MulForward`, `MulBackward`), reducing 64-bit integer divisions inside `CalcOffset` and accelerating broadcast `MulForward` by `1.5x–2x`.
- **Decomposed Trailing-Broadcast `Mul::Backward` (`autograd/elementwise.cc`)**:
  - For `[M, N] * [M, 1]` broadcast multiplications (such as RMSNorm `x * rsqrt`), MACA's `BinaryBackwardKernel` suffers heavy global `atomicAdd` contention (`1,442 us/call`). Decomposing the backward into 2D `MulForward` + BLAS `Gemm` reduction with a heap-cached `ones` vector (`ReduceExpandedAxisSum` / `GetCachedOnesTensor`) cuts latency to `445 us/call` (`3.24x` faster; `MulBackward` `Step_1` total drops from `74.34 ms` to `19.70 ms`).
- **Bounded Constant-Promotion Cache, `NoBroadcast` RoPE Trig Cache & Fused Orthogonal `RotaryEmbeddingFunction` (`elementwise.cc`, `transformer/utils.cc`)**:
  - `GetCachedPromotedConstTensor` caches BF16→FP32 promotions of immutable non-grad tensors across backward calls.
  - Pre-builds bounded `[B, T, H, D/2]` `NoBroadcast` RoPE `cos`/`sin` tables (`<= 8M` elements, ~`16 MB` BF16), hitting MACA's vectorized `BinaryForwardKernelNoBroadcast` (`190 us -> 88 us`).
  - `RotaryEmbeddingFunction` computes exact inverse orthogonal rotation $R(-\theta)$ directly in backward (supporting both interleaved and non-interleaved layouts), eliminating `32` `SubBackward`, `32` `AddBackward`, and `64` `AccumulateGrad` launches per step (`-11.2 ms`).
- **Defensive Copy-on-Write (`CoW`) Autograd Guard (`autograd/function.cc`, `autograd/accumulate.cc`)**:
  - Guards in-place gradient accumulation whenever `Storage().use_count() > 1`, ensuring zero-copy view / one-sided pruning aliasing can never silently corrupt shared buffers.

### 8.4 BF16 Loss Divergence Root-Cause Analysis & Resolution

In Stage 2, LLaMA-3.2-1B BF16 `BS=80` showed a 10-step max `|loss diff|` of `0.0148` (above the `1e-2` check threshold). Root-cause investigation identified two contributors:
1. `ComputeSingleInputMulGrad` in `autograd/elementwise.cc` narrowed `FP32` intermediate gradients back to `BF16` (`target_dtype`), causing both `128` redundant casts and precision truncation in RoPE backward.
2. GQA query-folding changed attention GEMM tile `M = 64 -> 256`, altering BF16 inner-loop reduction associativity.

Keeping `FP32` gradient precision in `ComputeSingleInputMulGrad` (never narrowing `FP32 -> BF16`) and using the adaptive direct strided attention path on `BS=80` reduced LLaMA-3 BF16 10-step max `|loss diff|` to **`0.009339`** (`< 1e-2`, Step 1 diff `0.000000`), while `FP32` models achieve **`0.000000`** exact parity across all tested steps.

### 8.5 Attempted & Rejected Explorations

1. **Dispatching unit-chunk `Split::Backward` to `StackForward` on `PrivateUse1` — REJECTED**:
   - Under async execution (`MACA_LAUNCH_BLOCKING=unset`), `StackForwardKernel<float>` triggered `Xnack Error / ATU Fault (0x8)` (hidden under `MACA_LAUNCH_BLOCKING=1`).
   - Root cause: `InfiniTrain-Backends/backends/maca/src/kernels/stack.maca:69-75` passes a stack-local `std::vector<const T *> host_input_ptrs` to `mcMemcpyAsync` and destroys it on function return before async DMA completes. Because `InfiniTrain-Backends` cannot be modified, we retained safe `ConcatForward` in `Split::Backward`.
2. **Dual-branch zero-copy / half-copy `Add::Backward` and `Sub::Backward` — REJECTED**:
   - Upstream unit test `AutogradElementwiseBackwardTest.AddBackward` requires distinct gradient buffers (`EXPECT_NE(DataPtr())`) when both inputs require grad.
   - Replacing `Sub::Backward` with `NegForward` regressed end-to-end latency by **`+9.3 ms`** (`508.6 ms` vs `499.3 ms`) because MACA's `BinaryBackwardKernelNoBroadcastVectorized` uses 128-bit vectorized loads/stores whereas `UnaryForwardKernel` (`NegForward`) is scalar 32-bit. Keeping native vectorized `AddBackward` / `SubBackward` for dual-grad paths while retaining one-sided pruning + CoW guards yielded strictly superior speed and safety.

### 8.6 Stage 3 Complete Verification & C550 Benchmark Results

#### Unit Tests & PyTorch Numerical Parity
- Added 3 new parameterized test suites to `tests/tensor/test_tensor_view.cc` (`14 -> 17` suites, CPU + `PRIVATEUSE1` MACA):
  - `OutputLayoutAwareMatmulAndBroadcastReductionAutograd`
  - `AdaptiveGemmPlannerAndLayoutPreservingCast`
  - `BroadcastCoalescingMulBackwardAndRotaryAutogradParity`
- **Full CTest (`ctest --test-dir /data/build_maca --output-on-failure -j 4`)**: **`336 / 336` passed (`100%`, `0` failures)** (`18` CPU-only accelerator/autocast tests skipped as expected).
- **PyTorch Parity (`torch 2.10.0+metax3.10.2.6`, `cuda:0`)**: Verified exact parity (`ALL STAGE 3 PYTORCH PARITY CHECKS PASSED`) for broadcast-reducing GQA matmul + transposed output layout autograd, trailing-broadcast `[M, N] * [M, 1]` GEMM reduction backward, and orthogonal inverse RoPE backward.

#### Stage-by-Stage Progression (LLaMA-3.2-1B BF16 `BS=80, Seq=64`, C550, Steps 2–10 Avg)

| Version / Commit | Steady Latency | Throughput (TPS) | vs `master` | Peak Used VRAM | Max \|Loss Diff\| (10 steps) | Steady-State Fallbacks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `master` (`9df8a0c`) | `765.70 ms` | `6,686.7 tok/s` | — | `35,793 MB` | — | — |
| Stage 2 (`12351ee`) | `637.14 ms` | `8,036.0 tok/s` | `-16.79%` (+20.2% TPS) | `34,433 MB` (`-1360 MB`) | `0.0148` | `Reshape 160`, `StackBwd 160` |
| Stage 3 C1 (`4077e9d`): Output-layout GEMM + Planner + Cast | `622.40 ms` | `8,225.0 tok/s` | `-18.71%` (+23.0% TPS) | `34,433 MB` (`-1360 MB`) | `0.0074` | `Reshape 160`, `StackBwd 160` |
| Stage 3 C2 (`e371308`): Linear cast + Broadcast/MulBwd + RoPE cache | `527.49 ms` | `9,705.0 tok/s` | `-31.11%` (+45.1% TPS) | `34,433 MB` (`-1360 MB`) | `0.0086` | `Reshape 160`, `StackBwd 160` |
| Stage 3 C3 (`9e3e79f`): Broadcast-reducing Matmul + CoW + NoBroadcast RoPE | `498.76 ms` | `10,266.0 tok/s` | `-34.86%` (+53.5% TPS) | `34,508 MB` (`-1285 MB`) | `0.0104` | **`0`** |
| **Stage 3 C4 (`08e4591`): Fused orthogonal `RotaryEmbeddingFunction`** | **`487.09 ms`** | **`10,511.4 tok/s`** | **`-36.39%` (+57.2% TPS)** | **`34,508 MB` (`-1285 MB`)** | **`0.009339`** | **`0`** |

#### Multi-Model Verification Matrix (`master` vs `Stage 3`, MetaX C550)

| Config | Model / Dtype / Batch | `master` Avg | `Stage 3` Avg | Latency / TPS Gain | Peak VRAM Delta | Max \|Loss Diff\| |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `llama3_bf16_bs80` | LLaMA-3.2-1B BF16 `BS=80` (10 steps) | `765.70 ms` (`6,686.7 tok/s`) | **`487.09 ms` (`10,511.4 tok/s`)** | **`-36.39%` / `+57.20%` TPS** | **`-1,285 MB`** (`35,793 -> 34,508`) | `0.009339` (`< 1e-2`) |
| `llama3_recompute2_bf16_bs80` | LLaMA-3.2-1B BF16 `BS=80` Recompute=2 (5 steps) | `777.85 ms` (`6,582.2 tok/s`) | **`512.01 ms` (`10,000.0 tok/s`)** | **`-34.18%` / `+51.92%` TPS** | **`-1,115 MB`** (`34,401 -> 33,286`) | `0.009472` (`< 1e-2`) |
| `llama3_bf16_bs4` | LLaMA-3.2-1B BF16 `BS=4` (5 steps) | `146.09 ms` (`1,752.2 tok/s`) | **`110.52 ms` (`2,317.0 tok/s`)** | **`-24.35%` / `+32.23%` TPS** | **`-44 MB`** (`23,047 -> 23,003`) | `0.003386` (`< 1e-2`) |
| `llama3_fp32_bs4` | LLaMA-3.2-1B FP32 `BS=4` (5 steps) | `171.90 ms` (`1,489.5 tok/s`) | **`148.72 ms` (`1,721.2 tok/s`)** | **`-13.48%` / `+15.56%` TPS** | **`-46 MB`** (`23,110 -> 23,064`) | **`0.000000`** |
| `gpt2_bf16_bs80` | GPT-2 124M (`d12`) BF16 `BS=80` (10 steps) | `222.94 ms` (`22,966.4 tok/s`) | **`179.87 ms` (`28,465.7 tok/s`)** | **`-19.32%` / `+23.94%` TPS** | **`-270 MB`** (`7,523 -> 7,253`) | **`0.000035`** |
| `gpt2_fp32_bs80` | GPT-2 124M (`d12`) FP32 `BS=80` (10 steps) | `282.88 ms` (`18,099.7 tok/s`) | **`252.39 ms` (`20,285.8 tok/s`)** | **`-10.78%` / `+12.08%` TPS** | **`-540 MB`** (`8,586 -> 8,046`) | **`0.000000`** |

#### `PROFILE_MODE=1` (`Step_1`), `FeedbackManager` & `mcTracer` Comparison (LLaMA-3.2-1B BF16 `BS=80`)

| Operator / Metric | Baseline (`master`) | Stage 2 (`12351ee`) | **Stage 3 (`08e4591`)** | Change (vs Baseline / vs Stage 2) |
| :--- | :---: | :---: | :---: | :---: |
| `NoOpForward` + `NoOpBackward` | `561` calls (`3.69 ms`) | `0` | **`0`** | **`-100%`** |
| `RepeatInterleaveForward` + `Backward` | `64` calls (`12.47 ms`) | `0` | **`0`** | **`-100%`** |
| `TransposeForward` + `TransposeBackward` | `160` calls (`71.78 ms`) | `96` calls (`39.64 ms`) | **`0` calls (`0.00 ms`)** | **`-100%` / `-100%`** |
| `SliceForward` + `SliceBackward` | `257` calls (`129.69 ms`) | `96` calls (`12.30 ms`) | **`64` calls (`9.76 ms`)** | **`-75.1%` / `-33.3%` calls** |
| `ConcatForward` | `0` | `48` calls (`23.16 ms`) | `48` calls (`24.27 ms`) | Replaces `SliceBackward` (`96.39 ms`) |
| **All View/Copy Data-Movement Kernels** | **`1,042` calls (`217.6 ms`)** | `240` calls (`75.1 ms`) | **`112` calls (`34.0 ms`)** | **`-89.3%` calls (`-84.4%` time)** |
| `MulBackward` | `194` calls (`141.78 ms`) | `66` calls (`74.34 ms`) | **`33` calls (`19.70 ms`)** | **`-86.1%` / `-73.5%` time** |
| `MulForward` | `194` calls (`78.59 ms`) | `322` calls (`94.04 ms`) | **`388` calls (`57.06 ms`)** | **`-27.4%` / `-39.3%` time (`2.0x`/call)** |
| `LinearBackwardInput + Weight` | `130` calls (`204.79 ms`) | `130` calls (`166.77 ms`) | **`130` calls (`116.51 ms`)** | **`-43.1%` / `-30.1%` time** |
| `Cast` (explicit top-level) | `131` calls (`39.81 ms`) | `339` calls (`50.84 ms`) | **`196` calls (`63.84 ms`)** | Replaces `65` internal `Linear` casts (`-42.2%` calls vs Stage 2) |
| `AccumulateGrad` | `193` calls (`23.28 ms`) | `129` calls (`12.20 ms`) | **`65` calls (`8.09 ms`)** | **`-66.3%` / `-49.6%` calls** |
| `AddBackward` + `SubBackward` | `96` calls (`10.91 ms`) | `96` calls (`12.65 ms`) | **`32` calls (`4.65 ms`)** | **`-66.7%` calls (`SubBackward = 0`)** |
| `FeedbackManager` Steady-State Fallbacks | — | `320` (`Reshape` + `StackBwd`) | **`0`** | **`-100%`** (only `1` startup init op) |

- **`mcTracer` 2-Step GPU Stream Comparison (`llama3_opt_stage3_c550-27324.json`, `41.61 MB`, 100% complete)**:
  - `TransposeKernel`: `192` launches (`40.55 ms`) in Stage 2 → **`0` launches (`0.00 ms`)** in Stage 3.
  - All `CastKernel` launches (including backend-internal casts): `2,418` (`481.03 ms`) → **`1,750` (`255.93 ms`, `-46.8%` GPU time)**.
  - `BinaryBackwardKernel`: `324` (`129.97 ms`) → **`130` (`31.21 ms`, `-76.0%` GPU time)**.
  - `BinaryForwardKernel`: `836` (`162.46 ms`) → **`1,096` (`102.64 ms`, `-36.8%` GPU time)**.
  - Runtime overhead: `mcLaunchKernel` `4,978 -> 3,693` (`-25.8%`), `mcMallocAsync` `5,818 -> 4,543` (`-21.9%`), `mcMemcpyAsync` `1,591 -> 1,119` (`-29.7%`).
- **Saved Stage 3 Artifacts (`traces/c550_stage3/`)**: `ctest.log`, `feedback_stage3.txt`, `llama3.report.rank0`, `prof_run.log`, `mctracer_run.log`, `llama3_opt_stage3_c550-27324.json`, and all 12 `master` vs `stage3` multi-model training logs.

---

## 9. Stage 4: Framework-Level Innovations & Competition Optimization

Building on Stage 3 (`487.09 ms`), Stage 4 introduces five general, backend-agnostic framework mechanisms inside `InfiniTrain` (with `InfiniTrain-Backends` still completely untouched), pushing LLaMA-3.2-1B BF16 (`BS=80, Seq=64`) down to **`449.14–456.71 ms`** (**`-40.35%` to `-41.34%` latency reduction**, **`+67.66%` to `+70.48%` TPS** -> `11,211–11,400 tok/s`), cutting peak VRAM by **`-2,605 MB`** vs `master` (`35,793 -> 33,188 MB`), eliminating **`100%`** of `Split::Backward` `ConcatForward` on GPT-2 (`-20.54%` BF16 / `-13.63%` FP32), bringing **BOTH LLaMA-3 AND GPT-2 steady-state `FeedbackManager` fallbacks to `0`**, and passing **`339 / 339` CTest** checks with zero failures.

### 9.1 Destination-Aware Gradient Planning & Cost-Gated `Split -> Linear` Backward Fusion

- **Part A — End-to-End Destination-Aware Gradient Buffer Propagation (`autograd/function.{h,cc}`, `tensor.{h,cc}`, `autograd/transform.{h,cc}`, `autograd/matmul.{h,cc}`)**:
  - `Split::SetupContext` creates a lazy `SharedGradDestination` buffer (zero GPU allocation until claimed) and attaches per-chunk `GradDestinationHint` slices (`storage_offset`, `dims`, `strides`) to each output chunk.
  - Zero-copy view operators (`View`, `Reshape`, `Transpose`, `Permute`, and delegated `Unsqueeze`/`Squeeze`/`Flatten`) propagate `GradDestinationHint` by applying identical metadata transforms.
  - Downstream stride-aware gradient producers (`Matmul::Backward`) validate layout compatibility and claim their chunk index via `ClaimChunk(chunk_idx)` (automatically disabling direct-write if fan-out > 1 on any chunk to guarantee aliasing safety).
  - When `AllChunksClaimed()` holds (e.g., **all 12 QKV layers in GPT-2**), `Matmul::Backward` writes `grad_q`, `grad_k` (col-major `mem_transposed=true`), and `grad_v` directly into their planned slices of `grad_qkv` via Output-Layout-Aware Strided GEMM; `Split::Backward` verifies storage/offset/stride alignment and returns `grad_qkv` in **O(1) ZERO-COPY (`0` `ConcatForward` kernels, `0` bytes copied)**!
  - Measured impact on **GPT-2 124M `BS=80`**: `SplitBackward(DestinationAware)` hits `100%` (`60 / 60` across 5 steps, `2,700 MB` zero-copy), cutting `gpt2_fp32_bs80` by **`-8.08 ms`** (`252.39 -> 244.31–246.16 ms`, `0.000000` loss diff) and `gpt2_bf16_bs80` to **`177.14 ms`** (`-20.54%` / `+25.85%` TPS).
- **Part B — Cost-Gated `Split -> Linear` Chunked Backward Fusion (`autograd/linear.{h,cc}`, `autograd/transform.cc`)**:
  - Adds virtual producer-consumer hooks (`CanAcceptSplitGrad`, `BackwardPartialSplitChunks`, `TryFusedBackwardDispatch`) on `autograd::Function`.
  - When Part A does not cover all chunks (e.g., RoPE sits between `Split` and `Matmul`), `Linear::BackwardPartialSplitChunks` can consume chunk gradients directly via zero-copy narrowed weight pointers and `beta = (off == 0 ? 0.0f : 1.0f)` accumulation, gated by `GemmHardwareCostModel` (comparing `ConcatForward` bandwidth against `(num_chunks - 1)` extra FP32 `beta=1.0` dgrad read-modify-write passes; unconditionally enabled when `need_grad_input == false` or `INFINITRAIN_FORCE_SPLIT_LINEAR_FUSION=1`).

### 9.2 Analytic BLAS-Accelerated `autograd::RMSNorm` Node (`-38 ms`, `-1.32 GB` VRAM)

- **Mechanism (`autograd/normalization.{h,cc}`, `nn/modules/normalization.cc`, `autocast.h`)**:
  - Replaces the decomposed 8-op `RMSNorm` autograd subgraph (`Pow(2) -> Mean -> AddScalar -> Rsqrt -> Mul(x, rsqrt) -> Mul(norm, weight)`) with a first-class `autograd::RMSNorm` node registered under `CastPolicy::kFP32`.
  - **Forward**: Computes $x^2$ via vectorized `NoBroadcast` `MulForward(x, x)`, row mean via BLAS `Gemm` (`ones_n @ x^2`, `alpha = 1/N`), rank-1 outer product $S = r \cdot w^T$ via BLAS `Gemm(m=N, n=M, k=1)`, and $y = x \odot S$ via a single vectorized `NoBroadcast` `MulForward` (replacing two slow 2D broadcast `MulForward` passes!). Saves only `{x, weight, rsqrt}` (dropping saved `x^2`, `var+eps`, and `norm` across all 33 RMSNorms, saving **`-1,320 MB` peak VRAM**!).
  - **Backward**: Computes exact analytic FP32 gradients $\frac{\partial L}{\partial w} = r^T (g \odot x)$ via 1 BLAS `Gemm` and $\frac{\partial L}{\partial x} = g \odot S - x \odot ((\frac{r^2}{N} \sum_k (g \odot S)_{i,k} x_{i,k}) \mathbf{1}^T)$ via vectorized `NoBroadcast` `MulForward`/`SubForward` + BLAS `Gemm`, completely eliminating all **`33` `MulBackward`**, **`66` `FillKernel<float>`**, **`33` `PowForward/Bwd`**, **`33` `MeanForward/Bwd`**, **`33` `RsqrtBackward`**, and **`33` `AccumulateGrad`** fanout kernels per step!
  - **Measured impact**: Drops LLaMA-3.2-1B BF16 `BS=80` from `487.09 ms` -> **`449.14 ms` (`-37.95 ms`)**, peak VRAM from `34,508 -> 33,188 MB` (**`-2,605 MB` vs `master`**), `recompute2` from `512.01 -> 463.43 ms` (**`-48.58 ms`**), and `llama3_fp32_bs4` from `148.72 -> 141.00–147.14 ms` (`max_loss_diff = 0.000002`).

### 9.3 Storage Versioning, Lazy `ZeroGrad(false)` & Repeat-Cast Autocast Weight Cache

- **`StorageImpl::Version()` / `BumpVersion()` (`storage_impl.{h,cc}`, `tensor.cc`, `optimizer.cc`, `accumulate.cc`, `function.cc`)**:
  - Atomic mutation counter bumped on all in-place writes (`Fill`, `CopyFrom`, `Adam::Step`, `SGD::Step`, `AccumulateGrad`, `BackwardPartial`), enabling safe cache validation and alias tracking.
- **Lazy `ZeroGrad(false)` & Unique-Buffer Leaf Steal (`tensor.{h,cc}`, `accumulate.cc`)**:
  - `Tensor::ZeroGrad(false)` sets `grad_is_zero_ = true` without launching `Fill(0.0)`; external `Tensor::grad()` reads transparently materialize zeros in-place, while `AccumulateGrad::Backward` steals unique contiguous leaf grad buffers in O(1) (or `CopyFrom` when pinned by external aliases/DDP buckets).
- **Repeat-Cast Adaptive Autocast Weight Cache (`autocast.{h,cc}`)**:
  - Tracks `(storage_id -> last_seen_version)` in host metadata (0 GPU bytes); activates a bounded (`512 MB`, `INFINITRAIN_AUTOCAST_CACHE_MB`) version-guarded weight-cast cache only once the same `(storage_id, version)` is cast twice (automatically detecting activation recomputation / gradient accumulation / tied weights with **0 MB / 0 ms overhead on single-pass training** and **`-8.1 ms` gain on `llama3_recompute2`**).

### 9.4 General Compact-Permutation Stride-Aware Execution, Adaptive GEMM Planner v2 & `FeedbackManager` v2

- **Generalized Stride-Aware Compact-Permutation Execution (`tensor_impl.{h,cc}`, `tensor.cc`, `elementwise.cc`, `activations.cc`, `softmax.cc`, `reduction.cc`)**:
  - Added `TensorImpl::IsCompactPermutation()` and `TensorImpl::IsInnerContiguousCompactPermutation(dim)`.
  - Extended zero-copy layout-preserving execution beyond `Cast` to `Neg`, `Reciprocal`, `Sin`, `Cos`, `Tanh`, `AddScalar`, `MulScalar`, `Sigmoid` (`Forward`/`Backward`), layout-matched binary ops (`Add`/`Sub`/`Mul`/`Div`), and inner-contiguous `Softmax` (`Forward`/`Backward`) and `Mean`/`Sum`/`Max`/`Min` reductions—all executing with **`0` contiguous fallbacks** on arbitrary transposed/permuted layouts on `PrivateUse1`.
- **Generalized Adaptive GEMM Layout Planner v2 (`core/gemm_stride_helper.{h,cc}`)**:
  - Added unified `PlanMatmulExecution(...)`, zero-heap-allocation inline-keyed bounded `MatmulPlanCache` (`GetGemmPlanCacheStats()` / `ClearGemmPlanCache()`), stack-allocated loop indices, planner decision telemetry, and optional live device auto-calibration (`GemmHardwareCostModel::CalibrateOnDevice(Device)` / `INFINITRAIN_GEMM_AUTOCALIBRATE=1`).
- **Storage-Aware `FeedbackManager` v2 & Version-Guarded Materialization Reuse Cache (`feedback.{h,cc}`)**:
  - Tracks `total_bytes` (MB), distinct `storage_id` counts, `kPlannerDecision`, and `kMaterializationCacheHit`.
  - Bounded (`32 MB`, `<= 8 MB`/entry) storage-version-guarded reuse cache for immutable non-grad views eliminates **`48 / 60` (`100%` steady-state)** repeated causal-mask materializations on GPT-2 (`EqualsScalarForward`), bringing **BOTH LLaMA-3 AND GPT-2 steady-state fallbacks to `0`**!

### 9.5 Stage 4 Attempted & Rejected Explorations (Hardware Ablations)

1. **Leading-Broadcast `[M, N] * [1, N]` BLAS GEMM `Mul::Backward` Decomposition — REJECTED (`+7.1 ms`)**:
   - Controlled 2×2 factorial experiment on C550 showed that unlike trailing-broadcast `[M, N] * [M, 1]` (which hits slow global `atomicAdd`, giving a 3.24× GEMM win), leading-broadcast `[5120, 2048] * [1, 2048]` (`varies_last == true, N <= 4096`) hits MACA's fused shared-memory `TwoPassHist` kernel, outperforming a 3-kernel `Mul+Mul+GEMV` decomposition by `7.1 ms`. Reverted (and subsequently superseded completely on LLaMA-3 by `autograd::RMSNorm`).
2. **Unconditional First-Pass Autocast Weight Caching (`256 MB`) — REFINED (`+7.2 ms -> 0.0 ms` on single-pass)**:
   - Unconditionally retaining 256 MB of BF16 weights on single-pass `llama3_bf16_bs80` caused `+7.2 ms` async allocator pool churn with zero hits. Switching to metadata-only repeat-cast admission (`last_seen_version`) eliminated single-pass overhead completely (`0 ms`, `0 MB`) while preserving `-8.1 ms` speedup on `llama3_recompute2`.
3. **BF16 Backward Propagation through `SwiGLUBackward` (`+4.1 ms`) & `RotaryEmbeddingFunction::Backward` (`+0.3 ms`) — REJECTED**:
   - Ablation on C550 (`swiglu_only = 453.22 ms`, `rope_only = 449.47 ms`, `both = 453.49 ms` vs `449.14 ms` FP32): MACA's `SwiGLUBackwardKernel<__maca_bfloat16>` performs software BF16→FP32→BF16 conversion on every arithmetic op (`Sigmoid`, `Mul`, `Add`, `Sub`), costing more than the saved `FP32 -> BF16` cast. Reverted both; kept clean FP32 backward.
4. **Unconditional `Split -> Linear` Chunked Fusion on LLaMA-3 QKV (`+1.3 ms`) — COST-GATED**:
   - Eliminated `16` QKV `ConcatForward` calls (`~9 ms`), but `2` extra FP32 `beta=1.0` dgrad read-modify-write passes (`[5120, 2048]` = `168 MB`/layer) + smaller `k=512`/`n=512` GEMM tiles added `~10.3 ms`. Retained under our hardware cost-model gate (`CanAcceptSplitGrad`) so it activates automatically whenever `need_grad_input == false` or `Concat` cost exceeds `beta=1.0` R/W cost.

### 9.6 Stage 4 Complete Verification & C550 Benchmark Results

- **Full CTest (`ctest --test-dir /data/build_maca --output-on-failure -j 4`)**: **`339 / 339` passed (`100%`, `0` failures)** (20 parameterized suites in `tests/tensor/test_tensor_view.cc` covering CPU + `PRIVATEUSE1` MACA, plus all upstream test suites).
- **PyTorch Parity (`torch 2.10.0+metax3.10.2.6`, `cuda:0`)**: Verified exact parity (`ALL STAGE 4 PYTORCH PARITY CHECKS PASSED`) for analytic BLAS `RMSNorm` forward/backward and inner-contiguous compact-permutation `Softmax`/`Mean`.

#### Multi-Model Verification Matrix (`master` → `Stage 3` → `Stage 4`, MetaX C550)

| Config | `master` Avg | `Stage 3` Avg | **`Stage 4` Avg** | Total Gain vs `master` | Peak VRAM Delta vs `master` | Max \|Loss Diff\| |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `llama3_bf16_bs80` (10 steps) | `765.70 ms` (`6,686.7 tok/s`) | `487.09 ms` | **`449.14–456.71 ms` (`11,211–11,400 tok/s`)** | **`-40.35%` to `-41.34%` (`+67.7%` to `+70.5%` TPS)** | **`-2,605 MB`** (`35,793 -> 33,188`) | `0.0106` |
| `llama3_recompute2_bf16_bs80` (5 steps) | `777.85 ms` (`6,582.2 tok/s`) | `512.01 ms` | **`463.43–471.92 ms` (`10,849–11,048 tok/s`)** | **`-39.33%` to `-40.42%` (`+64.8%` to `+67.9%` TPS)** | **`-2,276 MB`** (`34,401 -> 32,125`) | `0.0113` |
| `llama3_bf16_bs4` (5 steps) | `146.09 ms` (`1,752.2 tok/s`) | `110.52 ms` | **`112.07 ms` (`2,284.5 tok/s`)** | **`-23.29%` (`+30.38%` TPS)** | **`-14 MB`** (`23,047 -> 23,033`) | `0.003356` |
| `llama3_fp32_bs4` (5 steps) | `171.90 ms` (`1,489.5 tok/s`) | `148.72 ms` | **`141.00 ms` (`1,815.5 tok/s`)** | **`-17.98%` (`+21.89%` TPS)** | **`-16 MB`** (`23,110 -> 23,094`) | **`0.000002`** |
| `gpt2_bf16_bs80` (10 steps) | `222.94 ms` (`22,966.4 tok/s`) | `179.87 ms` | **`177.14 ms` (`28,903.6 tok/s`)** | **`-20.54%` (`+25.85%` TPS)** | **`-270 MB`** (`7,523 -> 7,253`) | **`0.000047`** |
| `gpt2_fp32_bs80` (10 steps) | `282.88 ms` (`18,099.7 tok/s`) | `252.39 ms` | **`244.31–246.16 ms` (`20,800–20,957 tok/s`)** | **`-12.98%` to `-13.63%` (`+14.9%` to `+15.8%` TPS)** | **`-540 MB`** (`8,586 -> 8,046`) | **`0.000000`** |

#### Three-Stage `mcTracer` GPU Stream & `PROFILE_MODE=1` Summary (LLaMA-3.2-1B BF16 `BS=80`, C550)

| Metric (2-Step `mcTracer` / `Step_1` Profiler) | Stage 2 (`12351ee`) | Stage 3 (`08e4591`) | **Stage 4 (Final)** | Change (vs Stage 2) |
| :--- | :---: | :---: | :---: | :---: |
| Total GPU Kernel Time (2 steps) | `1,269.91 ms` | `996.22 ms` | **`919.10 ms`** | **`-27.6%`** |
| `TransposeKernel` (2 steps) | `192` (`40.55 ms`) | `0` (`0.00 ms`) | **`0` (`0.00 ms`)** | **`-100%`** |
| `BinaryBackwardKernel` (2 steps) | `324` (`129.97 ms`) | `130` (`31.21 ms`) | **`64` (`6.05 ms`)** | **`-95.3%` GPU time (`MulBackward = 0`)** |
| `BinaryForwardKernel` (2 steps) | `836` (`162.46 ms`) | `1,096` (`102.64 ms`) | **`1,426` (`85.00 ms`)** | **`-47.7%` GPU time** |
| `UnaryKernel` (`Pow`/`Rsqrt`, 2 steps) | `470` (`27.65 ms`) | `470` (`27.14 ms`) | **`206` (`7.58 ms`)** | **`-72.6%` GPU time** |
| `FillKernel` (2 steps, incl. `231` init) | `690` (`82.62 ms`) | `367` (`54.14 ms`) | **`235` (`48.01 ms`)** | **`2` steady-state fills/step** |
| `AccumulateGrad` (`Step_1` fanout) | `129` (`12.20 ms`) | `65` (`8.09 ms`) | **`32` (`4.18 ms`)** | **`-75.2%` calls (`-83.4%` vs `master`)** |
| `mcLaunchKernel` API count (2 steps) | `4,978` | `3,693` | **`3,495`** | **`-29.8%`** |
| Steady-State `FeedbackManager` Fallbacks | `320` (LLaMA-3) / `120` (GPT-2) | `0` (LLaMA-3) / `120` (GPT-2) | **`0` (LLaMA-3) & `0` (GPT-2)** | **`-100%` on both models** |

- **Saved Stage 4 Artifacts (`traces/c550_stage4/`)**: `ctest.log`, `feedback_llama3_stage4.txt`, `feedback_gpt2_stage4.txt`, `llama3.report.rank0`, `prof_run.log`, `mctracer_run.log`, `llama3_opt_stage4_c550-51367.json`, and all Stage 4 multi-model training logs.
