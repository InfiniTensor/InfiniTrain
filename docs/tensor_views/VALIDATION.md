# Validating tensor views

[Submission and code map](README.md) · [Device reports and case data](experiments/README.md) · [Design](DESIGN.md)

## Review the change

Configure the normal build with `BUILD_TEST=ON`. Enable `USE_CUDA` for device coverage. Run `ctest --test-dir build --output-on-failure` after building the test targets.

| Question | Regression coverage |
| --- | --- |
| Can an alias exceed storage or change the destination after a failed rebind? | [Bounds](../../tests/tensor/test_layout_bounds.cc), [view semantics](../../tests/tensor/test_tensor_views.cc) |
| Do native and fallback kernels respect non-contiguous inputs? | [Strided operators](../../tests/tensor/test_strided_ops.cc) |
| Does backward preserve borrowed gradients and accumulate independent columns? | [Leaf gradients](../../tests/tensor/test_view_gradients.cc), [branch merges](../../tests/autograd/test_autograd.cc) |
| Does a resumed Adam update preserve unselected columns? Does an invalid target leave the step unchanged? | [Optimizer state](../../tests/optimizer/test_view_training.cc) |

The R79 single-GPU run on NVIDIA RTX PRO 6000 Blackwell Server Edition passed 319 host tests with 27 skipped. On CUDA, 331 tests passed and 6 were skipped. The three new regression tests in [test_view_gradients.cc](../../tests/tensor/test_view_gradients.cc) cover independent head gradients, short-axis order and recovery after a finite-input overflow.

## Reproduce the model comparison

The primary Blackwell comparison used upstream `bf8d20836ba800084e78caface3022bcb282f964` and R79 commit `1816aec8c0c5aae8060cfdb12131fe9c45fba1f2`. All later changes in this update are documentation or data. The [source configuration](../../scripts/test_config.json) and [runner](../../scripts/run_models_and_profile.bash) are unchanged.

1. Use separate checkouts and fresh build, checkpoint and log paths. The runner clears its working directories. Set input paths in both copies of the JSON configuration and verify the [input digests](experiments/rtx-pro-6000-blackwell/r79-inputs.sha256). Both LoRA adapters were reference exports. The Mixtral input came from a zero-iteration Megatron export.
2. For the single-GPU comparison, retain only the test IDs listed in [r79-tests.json](experiments/rtx-pro-6000-blackwell/r79-tests.json) within each matching group. Keep their original arguments. Run basic, recompute, LoRA and checkpoint for GPT-2 and Llama, and moe for Mixtral. Disable Qwen3 for this subset. The full matrix uses the complete test configuration and requires additional devices.
3. The CUDA run used Release, CUDA and OpenMP enabled, NCCL disabled, tests enabled and native SM120 code generation. Run the baseline first with an empty `variables.COMPARE_LOG_DIR`. Point the candidate's value to the baseline model log directory. Set `RUN_PROFILE_TEST` and `RUN_CTEST` to true. Use the same compiler options and GPU for each side.
4. From each checkout, set `CONFIG` to the absolute path of its prepared configuration. Keep the two model logs, run metadata and profiler reports for each case. [The run index](experiments/rtx-pro-6000-blackwell/r79-logs.csv) records the corresponding digests by build, case and side.

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MAX_TEST_ATTEMPTS=1
bash scripts/run_models_and_profile.bash --test-config "$CONFIG"
```

The recorded single-device run selected 32 configurations from five groups. It used nvcc 13.0.88, CUDA Runtime 13.0.96, cuBLAS 13.1.1.3, SM120 and four OpenMP threads. The same seven input digests and five unmodified test scripts were checked on each side. The full matrix also requires 188 multi-GPU configurations, which remain untested. The original organizers' checksums for the LoRA and Mixtral files are pending.

## Timing and correctness

Compute mean step time and mean tokens per second separately for all logged step numbers above 1. For a resumed process, include all steps from 31 through 50. Check peak memory and absolute loss error on every step. Restore each side from its own step-30 checkpoint. Evaluate Release and Profile separately. The runner can complete even when comparison fails, so read the comparison output and inspect the [paired losses](experiments/rtx-pro-6000-blackwell/r79-release-steps.csv).

## Results and limitations

| Release comparison with original upstream | Cases meeting all checks | Loss steps within tolerance |
| --- | ---: | ---: |
| GPT-2 | 11/14 | 212/240 |
| Llama | 14/14 | 240/240 |
| Mixtral | 4/4 | 40/40 |
| Total | 29/32 | 492/520 |

The absolute per-step limits are 0.01 for BF16 and 0.00001 for FP32. All 32 cases met the throughput floor of 80% and neither memory peak increased. GPT-2 BF16 failed in the small basic, checkpoint and resume cases. Resume matched each corresponding candidate loss at the printed precision in all 80 comparisons. A separate profiling build passed 28/32, with one more failure in the Llama BF16 checkpoint case.

For Llama BF16 B80 T64, mean step time over steps 2–10 went from 274.68 to 204.29 ms. Peak used memory went from 35,793 to 31,250 MB. Eight independent traced steps averaged 417.125 versus 16.125 launches of the slice, transpose and strided copy kernels. A device copy of about 1.31 GB per step remains. These timings include all changes in this revision. Of 40 isolated microbenchmarks, 19 slowed down, with the largest increase of 6.99% in FP32 Linear forward.

A separate upstream control changed only the CUDA elementwise and embedding reductions. Against this control, both builds passed 32/32 with 520/520 losses within tolerance. This isolates reduction sensitivity. The primary table retains every original failure. The comparator also reads the top-level summary as an extra case when comparing two closed log directories. The table uses the original comparison scripts on just the 32 pairs of training logs, each verified by digest.
