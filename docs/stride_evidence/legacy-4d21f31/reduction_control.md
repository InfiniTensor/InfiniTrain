# 广播梯度求和顺序对照

此实验仅帮助分析数值差异。下列片段没有编入参赛框架和性能探针的默认构建。原版与参赛版各取一份独立的检出副本，共用同一组诊断改动，只比较相同更新次数的 Loss。不要将诊断副本提交给正式 runner 或用于加速结论。

## 如何复查

1. 在基线 `4503ea0` 与参赛版本 `4d21f31` 的两个独立副本中打开 `infini_train/src/kernels/cuda/elementwise.cu`。在二元 `LaunchBackward(FuncA fun_a, FuncB fun_b, ...)` 的模板声明之前插入下面两个内核。它们对一个输出行或通道使用一个 256 线程的固定归约树。
2. 在这个 `LaunchBackward` 中，`const size_t num_elements = grad_output->NumElements();` 之后、原连续快路径之前插入第二段。其他分支保持不变。只固定行或通道时，只插入相应内核及其分派。
3. 按[构建与测量手册](../../../tools/stride_eval/README.md)将两个诊断副本分别编译到独立目录，使用相同 `stride_train` 探针和 `review16` 环境。用 `--ablate --rounds 3 --warmup 5 --steps 15` 产生 20 次更新，另用 `--steps 55` 产生 60 次更新。对照 `diagnostic_loss.csv` 与 `diagnostics.json` 中的 `rows`、`columns`、`rowcol` 及 `extended`。本地实验重编该编译单元后替换了各自静态库副本中的同名对象，未覆盖正常的可执行文件。
4. 这个干预同时改变了并行归约方法和浮点运算顺序。观察到相同日志值不能证明所有中间梯度逐位一致，也不能抵消默认版本的超限记录。

## 控制内核

```cpp
// Diagnostic only. Pin the order for [B,T,D] x [B,T,1].
template <typename A, typename B>
__global__ void RowControl(float *da, float *db, A fa, B fb, size_t width,
                           const float *grad, const float *a, const float *b) {
  __shared__ float partial[256];
  const int t = threadIdx.x;
  const size_t r = blockIdx.x;
  float acc = 0.0f;
  for (size_t j = t; j < width; j += blockDim.x) {
    size_t i = r * width + j;
    const float av = a ? a[i] : 0.0f;
    const float bv = b ? b[r] : 0.0f;
    da[i] = Mul<float>(grad[i], fa(av, bv));
    acc += __fmul_rn(grad[i], fb(av, bv));
  }
  partial[t] = acc;
  __syncthreads();
  for (int n = 128; n > 0; n /= 2) {
    if (t < n) {
      partial[t] += partial[t + n];
    }
    __syncthreads();
  }
  if (t == 0) {
    db[r] = partial[0];
  }
}

// Diagnostic only. Pin the order of reduction for dense FP32 [*,D] x [D].
template <typename A, typename B>
__global__ void ChannelControl(float *da, float *db, A fa, B fb, size_t count,
                               size_t width, const float *grad, const float *a,
                               const float *b) {
  __shared__ float partial[256];
  const int t = threadIdx.x;
  const size_t c = blockIdx.x;
  float acc = 0.0f;
  for (size_t i = c + t * width; i < count; i += width * blockDim.x) {
    const float av = a ? a[i] : 0.0f;
    const float bv = b ? b[c] : 0.0f;
    da[i] = Mul<float>(grad[i], fa(av, bv));
    acc += __fmul_rn(grad[i], fb(av, bv));
  }
  partial[t] = acc;
  __syncthreads();
  for (int n = 128; n > 0; n /= 2) {
    if (t < n) {
      partial[t] += partial[t + n];
    }
    __syncthreads();
  }
  if (t == 0) {
    db[c] = partial[0];
  }
}
```

## 分派条件

```cpp
  if constexpr (std::is_same_v<T, float>) {
    if (b_dims.size() == a_dims.size() && a_dims.size() > 1 &&
        a_dims == out_dims && b_dims.back() == 1 && num_elements &&
        output_b->NumElements() * a_dims.back() == num_elements &&
        grad_output->IsContiguous() && ((!inputs || inputs->IsContiguous()) && ...)) {
      RowControl<<<output_b->NumElements(), 256, 0, stream>>>(
          output_a_ptr, output_b_ptr, fun_a, fun_b, a_dims.back(),
          grad_output_ptr, static_cast<const T *>(inputs ? inputs->DataPtr() : nullptr)...);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
    if (b_dims.size() == 1 && a_dims.size() > 1 && a_dims == out_dims &&
        a_dims.back() == b_dims[0] && num_elements && grad_output->IsContiguous()
        && ((!inputs || inputs->IsContiguous()) && ...)) {
      ChannelControl<<<b_dims[0], 256, 0, stream>>>(
          output_a_ptr, output_b_ptr, fun_a, fun_b, num_elements, b_dims[0],
          grad_output_ptr, static_cast<const T *>(inputs ? inputs->DataPtr() : nullptr)...);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }
```
