# CPU 编译参数对照

在 80b71d4 上用 Windows、Core i5-12400、MinGW GCC 15.1、PyTorch 2.16.0+cpu 测量。四线程 FP32，每批 8 张合成图，种子 2026。每个进程预热 2 步、计时 5 步，每种实现运行三轮，轮换先后顺序。[各轮均值及运行顺序](cpu_paired.json) 保留毫秒原值。中位吞吐按 8000 除以三轮平均步耗时的中位数计算。小批量短测只用于选择本机编译参数，不计作正式 GPU 成绩。

| 模型 | 通用 CPU（张/秒） | 本机 128 位（张/秒） | 提升 | PyTorch（张/秒） |
|---|---:|---:|---:|---:|
| ResNet-18 | 15.44 | 28.02 | 81.5% | 57.08 |
| MobileNetV2 | 31.16 | 34.44 | 10.5% | 89.63 |

通用构建及参考生成步骤见 [中期报告](../MIDTERM.md)。本机仅设 `-march=native` 时，卷积前向中遇到未对齐的 256 位栈写入并异常退出。因此单独限制向量和搬移宽度，未更改默认构建。两种构建均通过 316 项 CPU 测试，另有 18 项跳过。不同处理器和编译器需重新验证。

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
cmake -S . -B build-native -G Ninja -DCMAKE_CXX_SCAN_FOR_MODULES=OFF -DCMAKE_BUILD_TYPE=Release \
  "-DCMAKE_CXX_FLAGS_RELEASE=-O2 -march=native -mprefer-vector-width=128 -mmove-max=128 -mstore-max=128 -DNDEBUG" \
  -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DUSE_OMP=ON -DBUILD_TEST=ON
cmake --build build-native --target cifar10 -j4
for order in "local native torch" "native torch local" "torch local native"; do
  for variant in $order; do
    if [ "$variant" = torch ]; then
      python scripts/pytorch_ref/benchmark_pytorch_cifar10.py --benchmark-only --device cpu \
        --cpu-threads 4 --seed 2026 --batch-sweep 8 --warmup-steps 2 --measure-steps 5
    else
      for m in resnet18 mobilenetv2; do
        PATH="$PWD/build-$variant/bin:$PWD/build-$variant/third_party/glog:$PATH" \
          "build-$variant/cifar10" --mode=benchmark --device=cpu --model="$m" --seed=2026 \
            --batch_size=8 --warmup_iters=2 --bench_iters=5
      done
    fi
  done
done
```

数值复核时保持参考文件不变，将报告命令中的执行文件替换为 `build-native/cifar10`，实际输出目录替换为 `actual_cpu_native`。同一组 7,668 项检查中，[通用版](cpu_matrix.md) 与 [本机版](cpu_native_matrix.md) 分别有 7 和 9 个场景完全通过，共 28 个场景。MobileNetV2 十步损失最大相对偏差从 4.699% 降至 1.910%，通过检查由 9/12 降至 7/12，仍未满足完整要求。

## 行区间优化

在 0e893cf 的 CPU Conv2d 上，预计算每个卷积核列对应的有效输出范围。反向将输入梯度在每个线程的独立行缓冲区内以 double 累加，保留核行、核列遍历顺序。通用构建的两个模型共 8,256 个输出张量文件逐字节相同。完整 7,668 条误差记录与原始 CSV 的 SHA-256 一致，仍为 7/28 场景通过。

同机使用上文的通用及本机两套参数，对每种构建按模型分别交错运行新旧二进制各三次，每次预热 2 步、测量 5 步，批量 8。ResNet-18 首轮先旧后新，MobileNetV2 首轮先新后旧，下一轮交换次序。详细数据见 [cpu_rows.json](cpu_rows.json)。与上方编译参数实验分开计算。

| 构建 | 模型 | 原始张/秒 | 优化张/秒 | 变化 |
|---|---|---:|---:|---:|
| 通用 | ResNet-18 | 15.74 | 17.48 | +11.0% |
| 通用 | MobileNetV2 | 30.48 | 30.37 | −0.4% |
| 本机 128 位 | ResNet-18 | 27.38 | 31.34 | +14.5% |
| 本机 128 位 | MobileNetV2 | 35.63 | 35.70 | +0.2% |

MobileNetV2 的 1×1 和深度卷积通常不经过这一展开路径。该模型的变动小于 0.4%，短测不足以支持提速结论。
