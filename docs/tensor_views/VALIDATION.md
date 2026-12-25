# Validating tensor views

## Review the change

Configure the normal build with `BUILD_TEST=ON`. Enable `USE_CUDA` for device coverage. Run `ctest --test-dir build --output-on-failure` after building the test targets.

| Question | Regression coverage |
| --- | --- |
| Can an alias exceed storage or change the destination after a failed rebind? | [Bounds](../../tests/tensor/test_layout_bounds.cc), [view semantics](../../tests/tensor/test_tensor_views.cc) |
| Do native and fallback kernels respect non-contiguous inputs? | [Strided operators](../../tests/tensor/test_strided_ops.cc) |
| Does backward preserve borrowed gradients and accumulate independent columns? | [Leaf gradients](../../tests/tensor/test_view_gradients.cc), [branch merges](../../tests/autograd/test_autograd.cc) |
| Does a resumed Adam update preserve unselected columns? Does an invalid target leave the step unchanged? | [Optimizer state](../../tests/optimizer/test_view_training.cc) |

The review build ran 318 CPU tests with 25 skipped and 328 CUDA tests with 6 skipped on one RTX 4060 Laptop GPU. The CUDA tests covered ten suites. All executed cases passed. These results precede two include-only edits. No model training was run for this revision.

## Compare training on the target hardware

Use the same weights, data, devices, topology, compiler flags and model settings for both builds. Run the original first, then point the candidate's `COMPARE_LOG_DIR` at its logs. Keep both configuration snapshots, metadata, model logs and profiler traces. From the repository root, the full runner command is

```bash
bash scripts/run_models_and_profile.bash --test-config scripts/test_config.json
```

The archived R77 experiment selected the 32 single-device configurations and used unmodified upstream `bf8d208` as the primary reference. On A100 40 GB, 29 passed. GPT-2 BF16 checkpoint and resume exceeded tolerance. Upstream Llama B80 FP32 ran out of memory. A separately stabilized reference passed all 32 comparisons. It serves only as a diagnostic. The 188 distributed configurations were not run.

Recheck the new revision independently before attributing any model speedup or loss result to it. [Earlier MACA evidence](https://github.com/InfiniTensor/InfiniTrain/tree/69e78b720da8422582ed5264c535814b0bba223a/docs/tensor_views) belongs to a different revision.
