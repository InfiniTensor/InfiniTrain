# 5af886d 平台测试截图

两张图取自 `5af886d14c5d6935dc877fb96bfa4baf5a349272` 的归档测试输出。每张保留 19 个视觉用例的原始终态行。图中日期为原运行时间。截图于整理阶段用 Chromium 对选取的日志行渲染生成。[来源与 SHA-256](来源.json)

| 平台 | 视觉单测 | 普通 FP32 |
| --- | --- | --- |
| CPU-only，Ubuntu 24.04.5 LTS | 17 项通过、2 项跳过、0 项失败 | 2/6 通过，参照冻结 CPU PyTorch 输出 |
| 单张 RTX 6000D，CUDA 12.8 | 18 项通过、1 项跳过、0 项失败 | 2/6 通过，参照冻结 RTX 5090 PyTorch 输出 |

CPU 逐条取自 `ci_vision_ops.log`。用例名和状态与 CTest JUnit 中对应记录一致。图中耗时来自视觉套件独立执行的日志。CUDA 逐条取自 `test_vision_cuda.stdout`，并核对同一执行的 JUnit、逐例回执和退出码。两端同版普通 FP32 各有四组训练超差。[CPU 图](cpu-vision.png) · [CUDA 图](cuda-vision.png)

CUDA 截图的实跑设备为单张 RTX 6000D。RTX 5090 为其普通 FP32 的评分参考来源。冻结训练版在 RTX 5090 的原测试截图可另查。[冻结版截图来源](../../../../验收汇总/20261202-CUDA-R2/平台测试截图/来源.json)

## 复现

从项目根目录运行。将 `CHROMIUM` 指向 Edge 或 Chromium 可执行文件，并将 `SCRATCH` 指向可写的已有临时目录。生成器读取团队归档，核对来源 SHA-256 和 38 条终态行，再写入一个新目录。

```sh
python -B evidence/review/render_candidate_platform_results.py \
  evidence/review/pr-candidate-20261208 "$SCRATCH/platform-test-screenshots" \
  --browser "$CHROMIUM" --scratch "$SCRATCH"
```

本轮在两套独立临时目录生成了相同字节的两张 1450×820 PNG 和来源清单。从正式路径回读核验了两图及来源摘要。每端删去一条终态行的本地对照均被生成器拒绝。
