"""Render the complete 5-page T2-2-2 technical report PDF (CPU + RTX 5090 V6)."""

import argparse
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle

NAMES = {"resnet18": "ResNet-18", "mobilenetv2": "MobileNetV2"}
INK = colors.HexColor("#172e31")
ACCENT = colors.HexColor("#176c66")
MUTED = colors.HexColor("#52666a")
LINE = colors.HexColor("#cad6d4")
WIDTH, HEIGHT = A4
LEFT = 42
BODY = WIDTH - 2 * LEFT
TOTAL_PAGES = 5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "rtx5090",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("output/pdf/cifar10-rtx5090-report.pdf")
    )
    parser.add_argument("--font", type=Path, help="Chinese TrueType font")
    args = parser.parse_args()
    candidates = [
        args.font,
        Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
    ]
    font = next((f for f in candidates if f and f.is_file()), None)
    if not font:
        parser.error("provide a Chinese TrueType font with --font")
    pdfmetrics.registerFont(TTFont("ReportCJK", str(font)))

    validation = json.loads((args.results / "validation.json").read_text())
    bench = json.loads((args.results / "benchmark.json").read_text())
    amp_bench = json.loads((args.results / "amp" / "amp_benchmark.json").read_text())
    summary = json.loads((args.results / "summary.json").read_text())
    metrics = validation["metrics"]
    scores = {(r["model"], r["batch"], r["world"]): r for r in bench["results"]}
    amp_scores = {(r["model"], r["amp"], r["batch"]): r for r in amp_bench}
    runs = summary["training"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    c = Canvas(str(args.output), pagesize=A4, pageCompression=1)
    c.setTitle("InfiniTrain 小型视觉模型训练支持技术报告 (T2-2-2 · V6)")
    c.setSubject(
        "设计文档、PyTorch 对齐与行为分析、CPU + RTX 5090 V6 全量性能与收敛验收"
    )

    def text(x, y, value, size=10, color=INK, font_name="ReportCJK"):
        c.setFont(font_name, size)
        c.setFillColor(color)
        c.drawString(x, HEIGHT - y, value)

    def paragraph(y, value, size=9.4):
        style = ParagraphStyle(
            "body",
            fontName="ReportCJK",
            fontSize=size,
            leading=size * 1.48,
            textColor=INK,
            wordWrap="CJK",
        )
        para = Paragraph(value, style)
        _, height = para.wrap(BODY, HEIGHT)
        para.drawOn(c, LEFT, HEIGHT - y - height)
        return y + height

    def section(y, title):
        text(LEFT, y, title, 13.0, ACCENT)

    def table(y, rows, widths, row_h=19.0, font_size=8.2):
        grid = Table(rows, colWidths=widths, rowHeights=row_h)
        grid.setStyle(
            TableStyle(
                [
                    ("FONTNAME", (0, 0), (-1, -1), "ReportCJK"),
                    ("FONTSIZE", (0, 0), (-1, -1), font_size),
                    ("TEXTCOLOR", (0, 0), (-1, -1), INK),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#deedeb")),
                    ("LINEBELOW", (0, 0), (-1, -1), 0.35, LINE),
                    ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 1),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
                ]
            )
        )
        _, height = grid.wrap(BODY, HEIGHT)
        grid.drawOn(c, LEFT, HEIGHT - y - height)
        return y + height

    def frame(page, title):
        text(
            LEFT,
            36,
            "2026 秋季启元人工智能大赛   /   训练系统赛道 T2-2-2   /   zy0521QAQ",
            8.8,
            MUTED,
        )
        text(LEFT, 72, title, 20.5)
        c.setStrokeColor(LINE)
        c.line(LEFT, 41, WIDTH - LEFT, 41)
        text(
            LEFT,
            HEIGHT - 24,
            "InfiniTrain V6   /   RTX 5090 (sm_120) + CPU   /   PR #285",
            8.2,
            MUTED,
        )
        text(WIDTH - 72, HEIGHT - 24, f"{page} / {TOTAL_PAGES}", 8.2, MUTED)

    # ================= PAGE 1: 设计文档与网络配置 =================
    frame(1, "一、系统设计、算子推导与网络结构配置")
    y = paragraph(
        90,
        "本项目基于 InfiniTrain (9df8a0c) 在原生 C++20/CUDA 框架内端到端实现 CIFAR-10 ResNet-18 与 MobileNetV2 (width_mult=1.0, CIFAR Stage 2 s=1) 训练全链路。运行期不向 PyTorch 或第三方训练框架回退核心计算；底层基础库仅使用已引入的 Apple Accelerate / Eigen (CPU)、cuBLAS、cuDNN 9.20.0、CUB 与 NCCL 2.28.3。",
        9.3,
    )
    facts = [
        (
            f"{sum(r['passed'] for r in metrics):,} / {len(metrics):,}",
            "RTX 5090 严格 FP32 全过",
        ),
        ("92.01% / 91.41%", "FP32 20轮 ResNet18 / MNV2"),
        ("35.6k / 34.8k img/s", "V6 AMP B=128 单卡峰值"),
    ]
    for i, (val, lbl) in enumerate(facts):
        x = LEFT + i * BODY / 3
        text(x, y + 26, val, 16.5, ACCENT, "Helvetica-Bold")
        text(x, y + 43, lbl, 9.0, MUTED)

    section(y + 70, "1.1 视觉算子 CPU / CUDA 架构与反向推导要点")
    y1 = paragraph(
        y + 84,
        "• Conv2d（普通/分组/1×1/Depthwise）：严格 FP32 路径下 CPU 采用 im2col+CBLAS/Eigen 与 1×1 零拷贝直算；CUDA 集成 cuDNN v9 Backend 确定性调优 (det=1, !tf32)、cuBLAS Pedantic 1×1/stride-2 GEMM 与 PTX 3×3 Depthwise/Stem 共享内存核。V6 AMP 路径保持激活全程 NHWC，Stem C=3→8 补齐、1×1 零拷贝 cuBLAS Tensor Core GEMM（dW 直出 FP32）、3×3 cuDNN v9 32 候选预热调优与滑窗 NHWC 3×3 Depthwise。<br/>"
        "• BatchNorm2d & FusedBnReLU：训练态有偏方差归一化、无偏方差 M/(M-1) 更新 running_var，评估态冻结统计量；反向精确计算 dβ=ΣdZ、dγ=ΣdZ·x̂ 及 dX=(γr/M)(M·dZ - dβ - x̂·dγ)。V6 NHWC AMP 采用 uint4 (LDG.128) + 纯 FP32 Warp 归约（规避 sm_120 1/64 FP64 瓶颈），前向 1 次 FMA、反向 2 次 FMA 融合写回。<br/>"
        "• MaxPool2d / AdaptiveAvgPool2d / FusedAddReLU / SGD：MaxPool2d 记录 argmax 索引并散加处理重叠窗口；GAP 针对 4/16/64 实现与 PyTorch 逐 bit 一致的 PtxPoolAverage<4/16/64>；FusedAddReLU 单核双写反向梯度；动量 SGD 对齐 PyTorch wd+momentum 顺序并支持单核 FusedMomentumSgdKernel + 4B 动态余弦 LR。",
        8.9,
    )

    section(
        y1 + 18,
        "1.2 统一网络结构与逐层 Shape（32×32 输入，weights/manifest.json 校验）",
    )
    net_rows = [
        [
            "模型 / 阶段",
            "算子配置（初始化：Conv Kaiming fan_out，FC N(0, 0.01)）",
            "输出 Shape",
        ],
        [
            "ResNet-18 Stem & S1",
            "Conv3×3(3→64,s=1)+BN+ReLU → 2×BasicBlock(64→64,s=1)",
            "[N, 64, 32, 32]",
        ],
        [
            "ResNet-18 S2 / S3 / S4",
            "BasicBlock(128,s=2) → (256,s=2) → (512,s=2) + GAP + FC(512→10)",
            "16² → 8² → 4² → [N,10]",
        ],
        [
            "MNV2 Stem & S1..S2",
            "Conv3×3(3→32,s=1) → IR(t=1,16,s=1) → 2×IR(t=6,24,s=1)",
            "[N, 24, 32, 32]",
        ],
        [
            "MNV2 S3 / S4..S5",
            "3×IR(t=6,32,s=2) → 4×IR(t=6,64,s=2) → 3×IR(t=6,96,s=1)",
            "16² → 8² → 8²",
        ],
        [
            "MNV2 S6..S7 & Head",
            "3×IR(160,s=2) → IR(320,s=1) → Conv1×1(1280) + GAP + FC(10)",
            "4² → 4² → [N,10]",
        ],
    ]
    y2 = table(y1 + 32, net_rows, [118, 286, BODY - 404], row_h=18.5, font_size=8.0)

    section(y2 + 18, "1.3 状态管理、原子 Checkpoint、DDP 与非连续输入边界")
    paragraph(
        y2 + 32,
        "• BN 与 Checkpoint：递归 Train()/Eval() 传播；running_mean/running_var/num_batches_tracked 隔离在 buffers_ 不入 Optimizer；单文件先写临时文件再 rename，完整持久化模型参数、BN buffers、按名索引 SGD 动量、调度器与游标，基于 (seed, epoch, sample_idx) 确定性哈希实现跨 epoch 逐位续训。<br/>"
        "• 单机双卡 DDP：LocalGroup (fork + NCCL/Unix socket) 执行交错无重叠分片（50,000=25,000+25,000，尾批 40+40）；AllocateFlatGrads 256B 对齐连续梯度缓冲 + 图内单次 PreMulSum 加权 ncclAllReduce。<br/>"
        "• 非连续输入：统一在框架层 Tensor::IsContiguous()/Contiguous() 物化（Transpose/Slice 输出连续内存），V6 is_nhwc_ 仅用于 CUDA AMP 4D 视觉张量，不引入复杂 View/Stride 引擎。",
        8.9,
    )
    c.showPage()

    # ================= PAGE 2: 20-Epoch 收敛与曲线 =================
    frame(2, "二、8 组完整 20-Epoch CIFAR-10 收敛与重载验收")
    section(
        92,
        "2.1 统一配方（B=128, 20 Epochs, SGD lr=0.1/mom=0.9/wd=5e-4, Cosine, CUDA Graph）",
    )
    run_order = [
        ("resnet18", "ResNet-18 FP32 (增强)"),
        ("resnet18-noaug", "ResNet-18 FP32 (无增强)"),
        ("resnet18-bf16", "ResNet-18 BF16 AMP (V6)"),
        ("resnet18-fp16", "ResNet-18 FP16 AMP (V6)"),
        ("mobilenetv2", "MobileNetV2 s=1 FP32 (增强)"),
        ("mobilenetv2-noaug", "MobileNetV2 s=1 FP32 (无增强)"),
        ("mobilenetv2-bf16", "MobileNetV2 s=1 BF16 AMP"),
        ("mobilenetv2-fp16", "MobileNetV2 s=1 FP16 AMP"),
    ]
    rows = [
        [
            "训练配置 (1×RTX 5090)",
            "Top-1",
            "门槛",
            "测试 Loss",
            "20轮耗时",
            "均吞吐(图/s)",
            "峰值显存",
        ]
    ]
    for key, label in run_order:
        r = runs[key]
        rows.append(
            [
                label,
                f"{r['eval']['accuracy']*100:.2f}%",
                f"≥{int(r['accuracy_target']*100)}%",
                f"{r['eval']['loss']:.4f}",
                f"{r['train_seconds']:.2f} s",
                f"{r['avg_images_s']:,.1f}",
                f"{r['peak_device_mib']} MiB",
            ]
        )
    y_after = table(106, rows, [154, 52, 42, 58, 60, 78, BODY - 444], row_h=19.0)
    c.drawImage(
        str(args.results / "training.png"),
        LEFT,
        HEIGHT - (y_after + 14 + BODY * 3.7 / 10),
        width=BODY,
        height=BODY * 3.7 / 10,
    )
    y_traj = y_after + 28 + BODY * 3.7 / 10
    section(
        y_traj,
        "2.2 逐 Epoch 收敛轨迹抽样（Train Loss / Test Top-1，8 组重载评估全部逐位一致）",
    )
    traj_rows = [
        ["模型 / 精度", "Epoch 1", "Epoch 5", "Epoch 10", "Epoch 15", "Epoch 20"],
        [
            "ResNet-18 FP32",
            "2.1197 / 35.98%",
            "0.8399 / 69.66%",
            "0.4367 / 79.06%",
            "0.2283 / 88.80%",
            "0.0839 / 92.01%",
        ],
        [
            "ResNet-18 BF16 (V6)",
            "2.1195 / 35.87%",
            "0.8342 / 69.84%",
            "0.4309 / 81.13%",
            "0.2236 / 88.81%",
            "0.0811 / 91.92%",
        ],
        [
            "ResNet-18 FP16 (V6)",
            "2.1701 / 36.08%",
            "0.8917 / 70.88%",
            "0.4496 / 79.09%",
            "0.2328 / 88.49%",
            "0.0878 / 91.78%",
        ],
        [
            "MNV2 s=1 FP32",
            "1.7493 / 41.14%",
            "0.6771 / 77.31%",
            "0.4860 / 79.44%",
            "0.2947 / 88.23%",
            "0.1359 / 91.41%",
        ],
        [
            "MNV2 s=1 BF16 (V6)",
            "1.8579 / 42.77%",
            "0.7096 / 75.62%",
            "0.5019 / 81.25%",
            "0.3037 / 87.34%",
            "0.1400 / 91.28%",
        ],
        [
            "MNV2 s=1 FP16 (V6)",
            "1.8676 / 45.31%",
            "0.6996 / 76.20%",
            "0.4996 / 81.71%",
            "0.3048 / 88.26%",
            "0.1423 / 91.17%",
        ],
    ]
    table(
        y_traj + 14,
        traj_rows,
        [110, 80, 80, 80, 80, BODY - 430],
        row_h=18.5,
        font_size=7.9,
    )
    c.showPage()

    # ================= PAGE 3: CPU + CUDA 严格 FP32 对齐与性能 =================
    frame(3, "三、CPU 与 CUDA 双端严格 FP32 数值对齐与基准对标")
    section(92, "3.1 双端逐项误差分布（B ∈ {1,8,128} × 32/64，严格禁用 TF32）")
    align_rows = [
        [
            "观测量（口径）",
            "设备",
            "项数/超阈",
            "均值 mean",
            "p50",
            "p95",
            "最大值 max",
            "阈值",
        ],
        [
            "Forward logits (max_abs)",
            "CPU",
            "24 / 0",
            "2.24e-07",
            "7.45e-09",
            "1.06e-06",
            "1.91e-06",
            "≤1e-4",
        ],
        [
            "Forward logits (max/rel)",
            "CUDA",
            "24 / 0",
            "1.02e-07",
            "0.00e+00",
            "4.77e-07",
            "4.77e-07 (1.88e-7)",
            "1e-3/1e-4",
        ],
        [
            "CrossEntropy Loss",
            "CPU/CUDA",
            "12+12 / 0",
            "5.96e-08",
            "0.00e+00",
            "2.38e-07",
            "2.38e-07",
            "≤1e-5",
        ],
        [
            "参数梯度 RN18 (rel_l2)",
            "CPU",
            "372 / 0",
            "8.34e-07",
            "7.45e-07",
            "1.80e-06",
            "4.19e-06",
            "≤1e-4",
        ],
        [
            "参数梯度 全模型 (rel_l2)",
            "CUDA",
            "1,320 / 0",
            "8.20e-07",
            "0.00e+00",
            "6.27e-06",
            "2.38e-05",
            "≤1e-3",
        ],
        [
            "更新后参数&BN (max_abs)",
            "CPU/CUDA",
            "5,232 / 0",
            "1.41e-08",
            "0.00e+00",
            "5.96e-08",
            "8.05e-07 / 1.30e-07",
            "≤1e-5",
        ],
        [
            "3步 Loss 轨迹 (rel_l2)",
            "CPU/CUDA",
            "36+36 / 0",
            "2.0e-4/9.9e-5",
            "0.00e+00",
            "7.28e-04",
            "5.85e-3 / 1.81e-3",
            "≤1e-2",
        ],
        [
            "单算子 & 专用 PTX",
            "CPU/CUDA",
            "276+289 / 0",
            "1.6e-8/1.3e-4",
            "0.00e+00",
            "9.31e-05",
            "4.18e-7 / 2.82e-2",
            "全过",
        ],
    ]
    y_al = table(
        106,
        align_rows,
        [118, 52, 58, 62, 48, 48, 82, BODY - 468],
        row_h=18.5,
        font_size=7.4,
    )
    y_al_p = paragraph(
        y_al + 8,
        "注：RTX 5090 CUDA 全量 4,297/4,297 项 0 失败（含 8×8 GAP PtxPoolAverage64 逐 bit 对齐）。Apple M5 Pro CPU 单算子、ResNet-18 与 MNV2 前向/Loss/参数/3步轨迹 100% 通过；MNV2 反向梯度 136/2,868 项（全部 max_abs ≤ 5.59e-7）因 C++ std::exp 与 PyTorch ARM64 SLEEF vexpf_u10 在 fc.bias 的 1-ULP (7.45e-9) 差异经无激活线性 proj_bn 零范数偏置（||b||≈1.4e-8）放大所致，对参数更新零影响。",
        8.3,
    )

    section(
        y_al_p + 16,
        "3.2 CPU (Apple M5 Pro, 1线程) 与 RTX 5090 单卡严格 FP32 吞吐对标（PyTorch 关闭 det）",
    )
    fp32_rows = [
        [
            "平台 & 模型",
            "配置 (W×B)",
            "InfiniTrain",
            "单步耗时",
            "PyTorch",
            "加速比",
            "IT 显存/RSS",
            "PT 显存/RSS",
        ],
        [
            "CPU ResNet-18",
            "1×128/2×64",
            "94.6 / 122.3",
            "1353/1046ms",
            "56.1 / 95.7",
            "1.69/1.28×",
            "952/571 MiB",
            "1259/945 MiB",
        ],
        [
            "CPU MNV2 (s=1)",
            "1×128/2×64",
            "59.8 / 111.6",
            "2140/1147ms",
            "33.2 / 62.0",
            "1.80/1.80×",
            "2022/1059",
            "3151/1857",
        ],
    ]
    for model in ("resnet18", "mobilenetv2"):
        for b in (32, 64, 128, 256):
            rec = scores[model, b, 1]
            it, pt = rec["native"], rec["pytorch"]
            fp32_rows.append(
                [
                    "5090 " + NAMES[model] + (" s=1" if model == "mobilenetv2" else ""),
                    f"1×{b}",
                    f"{it['images_s']:,.1f}",
                    f"{it['ms_step']:.2f} ms",
                    f"{pt['images_s']:,.1f}",
                    f"{rec['ratio']:.2f}×",
                    f"{it['rank0_peak_device_mib']:.0f} MiB",
                    f"{pt['rank0_peak_device_mib']:.0f} MiB",
                ]
            )
    y_fp = table(
        y_al_p + 30,
        fp32_rows,
        [88, 56, 62, 64, 56, 52, 66, BODY - 444],
        row_h=18.0,
        font_size=7.4,
    )
    paragraph(
        y_fp + 8,
        "注：CPU B=32/64/128/256 全四档领先 PyTorch 1.69×–2.04×；RTX 5090 上 PyTorch 关闭 cudnn.deterministic 并开启默认 foreach=True，ResNet-18 B=128 达 10,862 img/s (1.30×)，MNV2 s=1 B=128 达 11,880 img/s (2.18×) 且省 30% 显存。V5 2×5090 ResNet-18 DDP 历史实测 19,027 img/s（1.70× 弱扩展，91.60%）。",
        8.5,
    )
    c.showPage()

    # ================= PAGE 4: V6 NHWC 引擎与 CUPTI Profiling =================
    frame(4, "四、V6 端到端 NHWC 引擎与 CUPTI 逐算子 MFU 剖析")
    section(92, "4.1 V6 原生 NHWC Blackwell Tensor Core 四大核心优化")
    y_v6 = paragraph(
        106,
        "1) 全链路零转置 NHWC 低精度域：Stem C=3→8 补齐后，Conv2d、Depthwise3x3、BatchNorm2d、FusedBnReLU、FusedAddReLU、Add 与 GAP 均原生保持 NHWC BF16/FP16，消除 V5 占耗时 28%–34% 的 NCHW↔NHWC 转置与精度来回转换；Autocast 改用 Detach()->To() 消除 50% 冗余梯度转换。<br/>"
        "2) 零拷贝 1×1 cuBLAS Tensor Core GEMM：NHWC 下 [NHW, Ci] 与 [Co, Ci] 行主序连续，MobileNetV2 34 层 1×1 卷积前反向直调 cublasGemmEx（dW 直出 FP32 主梯度），102 次 GEMM 总耗时仅 0.89 ms。<br/>"
        "3) cuDNN v9 32 候选满频预热调优：联合 HEUR_MODE_B 与 HEUR_MODE_A 在 Boost 满频时钟下筛选最优 3×3 引擎，ResNet-18 单层 3×3 卷积达 174.8–188.7 TFLOPS（83%–90% 峰值）。<br/>"
        "4) LDG.128 向量化纯 FP32 Warp BN + 滑窗 Depthwise + 全图 CUDA Graph：uint4 128-bit 向量化访存 + 纯 FP32 Warp Finalize 规避 RTX 5090 1/64 FP64 瓶颈；纵向三行/横向三像素滑窗 Depthwise 降低 3× 全局读；全图单次捕获 CUDA Graph 隐藏 CPU 数据增强与启动延迟。",
        8.9,
    )

    section(
        y_v6 + 18,
        "4.2 B=128 单步 CUPTI 逐算子耗时剖析（RTX 5090 FP32 104.8 / AMP 209.5 TFLOPS）",
    )
    op_rows = [
        [
            "算子类别 (稳态单步)",
            "ResNet-18 FP32",
            "ResNet-18 BF16 (V6)",
            "MNV2 s=1 FP32",
            "MNV2 s=1 BF16 (V6)",
        ],
        [
            "Conv2d (Fwd+dX+dW)",
            "10.650 ms (85.8%)",
            "2.737 ms (77.9%, 74.3% MFU)",
            "5.665 ms (54.2%)",
            "1.885 ms (55.6%)",
        ],
        [
            "BatchNorm / FusedBnReLU",
            "1.088 ms (8.8%)",
            "0.451 ms (12.8%)",
            "3.426 ms (32.8%)",
            "1.348 ms (39.8%)",
        ],
        [
            "Elem / AddReLU / Act",
            "0.546 ms (4.4%)",
            "0.127 ms (3.6%)",
            "1.082 ms (10.3%)",
            "0.052 ms (1.5%)",
        ],
        [
            "FusedMomentumSGD (1核)",
            "0.124 ms (1.0%)",
            "0.126 ms (3.6%)",
            "0.022 ms (0.2%)",
            "0.023 ms (0.7%)",
        ],
        [
            "Cast / Pool / CE / Misc",
            "0.012 ms (0.1%)",
            "0.074 ms (2.1%)",
            "0.260 ms (2.5%)",
            "0.080 ms (2.4%)",
        ],
        [
            "单步 GPU 活跃总计",
            "12.420 ms (286核)",
            "3.516 ms (57.8% GPU MFU)",
            "10.455 ms (518核)",
            "3.388 ms (640核)",
        ],
    ]
    y_op = table(
        y_v6 + 32, op_rows, [118, 86, 120, 86, BODY - 410], row_h=19.5, font_size=7.8
    )

    section(
        y_op + 22,
        "4.3 16 组 V6 AMP 单卡常驻吞吐对标 PyTorch AMP（det=False, foreach=True）",
    )
    amp_rows = [
        [
            "模型 / 精度",
            "B=32",
            "B=64",
            "B=128 (单步)",
            "B=256",
            "B=128 PT AMP",
            "加速比",
        ]
    ]
    for model in ("resnet18", "mobilenetv2"):
        for amp in ("bf16", "fp16"):
            r32 = amp_scores[model, amp, 32]["native"]["images_s"]
            r64 = amp_scores[model, amp, 64]["native"]["images_s"]
            rec128 = amp_scores[model, amp, 128]
            r128 = rec128["native"]["images_s"]
            ms128 = rec128["native"]["ms_step"]
            pt128 = rec128["pytorch"]["images_s"]
            r256 = amp_scores[model, amp, 256]["native"]["images_s"]
            amp_rows.append(
                [
                    f"{NAMES[model]} {amp.upper()}",
                    f"{r32:,.1f}",
                    f"{r64:,.1f}",
                    f"{r128:,.1f} ({ms128:.2f}ms)",
                    f"{r256:,.1f}",
                    f"{pt128:,.1f}",
                    f"{rec128['ratio']:.2f}×",
                ]
            )
    table(
        y_op + 36,
        amp_rows,
        [104, 58, 60, 102, 62, 64, BODY - 450],
        row_h=20.0,
        font_size=8.0,
    )
    c.showPage()

    # ================= PAGE 5: Kernel 演进、行为分析、兼容性与复现 =================
    frame(5, "五、Kernel 演进对比、MVP 边界与完整复现指南")
    section(92, "5.1 V5 → V6 混合精度核心优化前后实测对比（B=128, RTX 5090 单卡）")
    kern_rows = [
        ["优化维度 / 模型配置", "V5 实测", "V6 实测", "提速 / 显存收益"],
        [
            "ResNet-18 BF16 AMP (常驻 / 20轮均)",
            "17,302 / 17,556/s",
            "35,607 / 33,533/s",
            "2.06× (显存 -43%, 29.8s完成20轮)",
        ],
        [
            "ResNet-18 FP16 AMP (常驻 / 20轮均)",
            "17,286 / 17,497/s",
            "35,638 / 33,513/s",
            "2.06× (显存 -43%, 29.8s完成20轮)",
        ],
        [
            "MobileNetV2 s=1 BF16 AMP (常驻 / 20轮均)",
            "10,347 img/s",
            "34,132 / 33,319/s",
            "3.30× (显存 -57%, 30.0s完成20轮)",
        ],
        [
            "MobileNetV2 s=1 FP16 AMP (常驻 / 20轮均)",
            "10,367 img/s",
            "34,754 / 33,940/s",
            "3.35× (显存 -57%, 29.5s完成20轮)",
        ],
    ]
    y_k = table(106, kern_rows, [168, 92, 102, BODY - 362], row_h=20.0, font_size=7.9)

    section(y_k + 22, "5.2 全维度兼容性矩阵与回归测试")
    compat_rows = [
        ["硬件平台", "模型", "Batch Size", "分辨率", "精度", "验收状态"],
        [
            "CPU (Apple M5 Pro)",
            "RN18, MNV2 s=1",
            "1,8,32,64,128,256",
            "32, 64",
            "严格 FP32",
            "314/314 CTest + 10组对标",
        ],
        [
            "CUDA 1-GPU (5090)",
            "RN18, MNV2 s=1",
            "1,8,32,64,128,256",
            "32, 64",
            "FP32/BF16/FP16",
            "10/10 CTest + 4,297项 + 8组20轮",
        ],
        [
            "CUDA 2-GPU (V5参照)",
            "RN18 DDP",
            "128, 256, 40+40, [3,2]",
            "32, 64",
            "FP32/BF16/FP16",
            "19,027/s (1.70×), 91.60%",
        ],
    ]
    y_c = table(
        y_k + 36,
        compat_rows,
        [96, 68, 94, 36, 72, BODY - 366],
        row_h=19.5,
        font_size=7.7,
    )

    section(y_c + 22, "5.3 MVP 边界、未完全对齐项与可扩展方向")
    y_m = paragraph(
        y_c + 36,
        "• MVP 边界：Conv2d 固定 dilation=1、zeros 填充与方形卷积核；AdaptiveAvgPool2d 支持 output_size=(1,1)；FP16 采用图内静态 loss scale (S=128) 而非动态 GradScaler；DDP 采用与 PyTorch 一致的局部 BN 统计（非 SyncBN）；本轮 V6 聚焦单卡验收，双卡 V6 待后续复测。<br/>"
        "• 后续可扩展方向：基于当前算子基座与 NHWC 通道尾抽象，可平滑扩展至 ViT Patch Embedding、ConvNeXt 大核 Depthwise、SyncBatchNorm、动态 GradScaler、多机 DDP 及 FP8 量化训练。",
        8.9,
    )

    section(y_m + 20, "5.4 代码质量门禁与一键复现命令（sm_120）")
    paragraph(
        y_m + 34,
        "• 代码规范：通过 clang-format 16.0.6 (--all --check) 与 black 26.10.1 --check；上游 gpt2/llama3/mixtral/mnist/qwen3 全部编通。<br/>"
        "• 复现命令（RTX 5090 需设置 CUDAARCHS=120 即 -DCMAKE_CUDA_ARCHITECTURES=120）：<br/>"
        "  CUDAARCHS=120 ./example/cifar10/gpu.sh build &amp;&amp; ./example/cifar10/gpu.sh regression -j2 -E '^ContextParallelCUDA\\.'<br/>"
        "  ./example/cifar10/gpu.sh verify --full --single-gpu --output build/validation.json<br/>"
        "  ./example/cifar10/gpu.sh benchmark --batches 32 64 128 256 --pair-batch 0 --warmup 10 --steps 30 --output build/benchmark.json<br/>"
        "  ./build/cuda/cifar10 --device=cuda --mode=train --model=resnet18 --batch=128 --epochs=20 --amp=bf16 --cuda_graph=true",
        8.6,
    )
    text(
        LEFT,
        770,
        "完整 Markdown 报告  example/cifar10/TECHNICAL_REPORT.md      实测归档  example/cifar10/results/rtx5090/",
        8.5,
        MUTED,
    )
    c.save()


if __name__ == "__main__":
    main()
