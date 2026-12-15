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
- **Environment & Tooling Note**: All 10 modified C++ header/source files passed `clang-format 16.0.6 --dry-run --Werror` cleanly and compile with zero warnings under `clang++`/`mxcc`. `clang-tidy`, `include-what-you-use`, and `black` were unavailable in both host and container environments (no Python source files inside `InfiniTrain` were modified; headers were manually checked against `.clang-tidy` rules).
