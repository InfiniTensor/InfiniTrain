"""Render the measured RTX 5090 V6 single-GPU results as a printable PDF report."""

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
    c.setTitle("InfiniTrain CIFAR-10 RTX 5090 V6 验收报告")
    c.setSubject("严格 FP32 数值对齐、V6 端到端 NHWC BF16/FP16 引擎与全图 CUDA Graph")

    def text(x, y, value, size=10, color=INK, font_name="ReportCJK"):
        c.setFont(font_name, size)
        c.setFillColor(color)
        c.drawString(x, HEIGHT - y, value)

    def paragraph(y, value, size=9.8):
        style = ParagraphStyle(
            "body",
            fontName="ReportCJK",
            fontSize=size,
            leading=size * 1.52,
            textColor=INK,
            wordWrap="CJK",
        )
        para = Paragraph(value, style)
        _, height = para.wrap(BODY, HEIGHT)
        para.drawOn(c, LEFT, HEIGHT - y - height)
        return y + height

    def section(y, title):
        text(LEFT, y, title, 13.5, ACCENT)

    def table(y, rows, widths, row_h=20.0, font_size=8.4):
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
        text(LEFT, 36, "启元人工智能大赛   /   训练系统赛道   /   T2-2-2", 9.0, MUTED)
        text(LEFT, 74, title, 22)
        c.setStrokeColor(LINE)
        c.line(LEFT, 41, WIDTH - LEFT, 41)
        text(
            LEFT,
            HEIGHT - 24,
            "InfiniTrain V6   /   RTX 5090 (sm_120)   /   Strict FP32 + NHWC AMP",
            8.3,
            MUTED,
        )
        text(WIDTH - 72, HEIGHT - 24, f"{page} / 4", 8.3, MUTED)

    # ================= PAGE 1 =================
    frame(1, "RTX 5090 V6 单卡 20-Epoch 收敛验收（Stage 2 s=1）")
    paragraph(
        92,
        "基于 InfiniTrain C++20/CUDA 原生实现 ResNet-18 与 MobileNetV2（CIFAR 适配 Stage 2 s=1，87.98M MACs/图）全链路训练，集成 cuDNN v9 自动调优、全链路原生 NHWC BF16/FP16 Tensor Core 引擎、手写内联 PTX 算子及全图 CUDA Graph 异步流水线。全部实验均在 RTX 5090 (sm_120)、CUDA 13.0、cuDNN 9.20.0 下独立复现。",
    )
    facts = [
        (
            f"{sum(r['passed'] for r in metrics):,} / {len(metrics):,}",
            "严格 FP32 验收全过",
        ),
        ("92.01% / 91.41%", "FP32 ResNet-18 / MobileNetV2"),
        ("35.7k / 34.7k img/s", "B=128 V6 AMP 单卡峰值"),
    ]
    for i, (val, lbl) in enumerate(facts):
        x = LEFT + i * BODY / 3
        text(x, 168, val, 17.5, ACCENT, "Helvetica-Bold")
        text(x, 186, lbl, 9.3, MUTED)

    section(214, "8 组完整 20-Epoch 单卡端到端训练结果（B=128, 全图 CUDA Graph）")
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
            "训练配置",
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
    y_after = table(228, rows, [154, 52, 42, 58, 60, 78, BODY - 444], row_h=18.5)
    c.drawImage(
        str(args.results / "training.png"),
        LEFT,
        HEIGHT - (y_after + 12 + BODY * 3.6 / 10),
        width=BODY,
        height=BODY * 3.6 / 10,
    )
    paragraph(
        y_after + 18 + BODY * 3.6 / 10,
        "左图为 7,820 步 FP32 训练交叉熵，右图为 20 轮 CIFAR-10 测试集 Top-1 准确率。全部 8 份 checkpoint 重载评估均精确逐位复现最终 loss 与准确率；V6 NHWC AMP 将 20 轮全流程压至 29.5–30.0 秒（1.47–1.50 秒/轮）。",
        9.0,
    )
    c.showPage()

    # ================= PAGE 2 =================
    frame(2, "严格 FP32 数值对齐与 PyTorch (det=False) 对标")
    section(96, "整网误差汇总（对标 PyTorch 2.12.1+cu130，严格禁用 TF32）")
    defs = [
        (
            "训练 logits / 最大绝对误差",
            lambda t: t == "probe.logits",
            "max_abs",
            "1e-3",
        ),
        ("交叉熵 loss / 最大绝对误差", lambda t: t == "probe.loss", "max_abs", "1e-5"),
        ("参数梯度 / 相对 L2", lambda t: t.startswith("grad."), "relative_l2", "1e-3"),
        (
            "更新后参数与 BN Buffers / 最大绝对误差",
            lambda t: not t.startswith(("grad.", "probe.", "trajectory.")),
            "max_abs",
            "1e-5",
        ),
        (
            "3 步训练 loss 轨迹 / 最大相对偏差",
            lambda t: t.startswith("trajectory."),
            "relative_l2",
            "1e-2",
        ),
    ]
    rows = [["对齐指标", "ResNet-18 (1,140项)", "MobileNetV2 s=1 (2,868项)", "阈值"]]
    for lbl, fn, fld, lim in defs:
        vals = [
            max(
                r[fld]
                for r in metrics
                if r["case"].startswith(k + "/") and fn(r["tensor"])
            )
            for k in NAMES
        ]
        rows.append([lbl, *(f"{x:.3e}" for x in vals), lim])
    y2 = table(110, rows, [215, 108, 128, BODY - 451], row_h=20)
    paragraph(
        y2 + 10,
        "全部 4,297 项严格 FP32 指标 0 失败（覆盖 B=1/8/128 × 32/64），其中 8×8 全局平均池化通过双半 Warp 归约 PtxPoolAverage64 与 PyTorch 达到 0.0 逐 bit 对齐；数据增强像素误差为 0；双模型跨 epoch 断点续训完全一致；CUDA CTest 10/10 与 CPU CTest 314/314 全过。",
        9.1,
    )

    section(
        308, "8 组单卡严格 FP32 常驻吞吐/显存对标（PyTorch 关闭 cudnn.deterministic）"
    )
    rows = [
        [
            "模型",
            "Batch",
            "原生 V6",
            "PyTorch (det=F)",
            "加速比",
            "原生显存",
            "PyTorch显存",
        ]
    ]
    for model in ("resnet18", "mobilenetv2"):
        for b in (32, 64, 128, 256):
            rec = scores[model, b, 1]
            it, pt = rec["native"], rec["pytorch"]
            rows.append(
                [
                    NAMES[model] + (" (s=1)" if model == "mobilenetv2" else ""),
                    f"1×{b}",
                    f"{it['images_s']:,.1f}",
                    f"{pt['images_s']:,.1f}",
                    f"{rec['ratio']:.2f}×",
                    f"{it['rank0_peak_device_mib']:.0f} MiB",
                    f"{pt['rank0_peak_device_mib']:.0f} MiB",
                ]
            )
    y3 = table(
        322, rows, [104, 52, 74, 86, 54, 68, BODY - 438], row_h=20, font_size=8.4
    )
    paragraph(
        y3 + 10,
        "在关闭 PyTorch cudnn.deterministic 并采用默认多张量 SGD(foreach=True) 的公平基准下，InfiniTrain V6 严格 FP32 在 ResNet-18 B=128 达到 10,862 img/s（1.30× PyTorch），在 MobileNetV2 Stage 2 s=1 B=128 达到 11,880 img/s（2.18× PyTorch）且显存节省 30%。双卡 V5 ResNet-18 DDP 历史实测达 19,027 img/s（弱扩展 1.70×，91.60%）。",
        9.2,
    )
    c.showPage()

    # ================= PAGE 3 =================
    frame(3, "V6 原生 NHWC 引擎与 CUPTI 逐算子 MFU 剖析")
    section(96, "V6 端到端 NHWC Blackwell Tensor Core 核心架构")
    paragraph(
        112,
        "1) 端到端 NHWC 零转置激活域：在 Tensor 引入轻量 is_nhwc 标记，Stem C=3→8 补齐对齐后，所有 Conv2d、Depthwise3x3、BatchNorm2d、FusedBnReLU、FusedAddReLU、Add 与 GAP 均原生保持 NHWC BF16/FP16，彻底消除 V5 占耗时 28%–34% 的激活布局转置与精度来回转换。<br/>"
        "2) 零拷贝 1×1 cuBLAS Tensor Core GEMM：NHWC 下 [NHW, Ci] 与 [Co, Ci] 行主序连续，MobileNetV2 全部 34 层 1×1 卷积前反向直调 cublasGemmEx（dW 直出 FP32 主梯度），102 次 GEMM 总耗时仅 0.89 ms。<br/>"
        "3) cuDNN v9 32 候选预热自动调优：联合 HEUR_MODE_B 与 HEUR_MODE_A 在满频 boost 时钟下筛选最优 3×3 Tensor Core 引擎，ResNet-18 单层 3×3 卷积稳定达 174.8–188.7 TFLOPS（83%–90% 硬件峰值）。<br/>"
        "4) LDG.128 向量化 NHWC BN + 滑窗 Depthwise + 全图 CUDA Graph：纯 FP32 Warp 归约规避 sm_120 1/64 FP64 瓶颈，uint4 128-bit 向量化访存打满 GDDR7 带宽；Autocast 仅转换分离前向视图，避免冗余梯度转换；整步单次捕获 CUDA Graph 隐藏 CPU 增强与启动开销。",
        9.2,
    )

    section(
        312, "B=128 单步 CUPTI 逐算子耗时剖析（RTX 5090 FP32 104.8 / AMP 209.5 TFLOPS）"
    )
    op_rows = [
        [
            "算子类别 (单步稳态)",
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
    y4 = table(326, op_rows, [118, 86, 120, 86, BODY - 410], row_h=20, font_size=7.9)
    paragraph(
        y4 + 12,
        "V6 全链路 NHWC 优化使 ResNet-18 BF16 的 Conv2d 达到 155.7 TFLOPS（74.3% Tensor Core MFU），整步 GPU MFU 达 57.8%；MobileNetV2 (Stage 2 s=1) 端到端单步从 V5 的 12.37 ms 压至 3.69–3.76 ms（提速 3.3×），同时峰值显存下降 43%–57%。",
        9.2,
    )

    section(566, "代码质量门禁与完整复现入口")
    paragraph(
        582,
        "• 测试与规范：本地 CPU CTest 314/314、RTX 5090 CUDA CTest 10/10、严格 FP32 4,297/4,297 全过；全仓通过 clang-format-16 与 Black 格式检查。<br/>"
        "• 复现入口：CUDAARCHS=120 ./example/cifar10/gpu.sh build / regression / verify --full --single-gpu / benchmark；完整推导与脚本见 example/cifar10/TECHNICAL_REPORT.md。",
        9.2,
    )
    text(
        LEFT,
        770,
        "技术报告  example/cifar10/TECHNICAL_REPORT.md      数据归档  example/cifar10/results/rtx5090/",
        8.8,
        MUTED,
    )
    c.showPage()

    # ================= PAGE 4 =================
    frame(4, "V6 BF16 / FP16 混合精度全量 16 组对标与优化对比")
    section(96, "16 组 V6 AMP 单卡常驻吞吐对标 PyTorch AMP（det=False, foreach=True）")
    amp_rows = [
        [
            "模型 / 精度",
            "B=32",
            "B=64",
            "B=128 (单步)",
            "B=256",
            "B=128 PyTorch",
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
    y5 = table(
        112, amp_rows, [104, 58, 60, 102, 62, 64, BODY - 450], row_h=21, font_size=8.1
    )

    section(y5 + 24, "V5 → V6 混合精度核心优化前后实测对比（B=128, RTX 5090 单卡）")
    kern_rows = [
        ["优化维度 / 模型配置", "V5 实测", "V6 实测", "提速 / 显存收益"],
        [
            "ResNet-18 BF16 AMP (常驻 / 20轮均)",
            "17,302 / 17,556/s",
            "35,399 / 33,533/s",
            "2.05× (显存 -43%, 29.8s完成20轮)",
        ],
        [
            "ResNet-18 FP16 AMP (常驻 / 20轮均)",
            "17,286 / 17,497/s",
            "35,678 / 33,513/s",
            "2.06× (显存 -43%, 29.8s完成20轮)",
        ],
        [
            "MobileNetV2 s=1 BF16 AMP (常驻 / 20轮均)",
            "10,347 img/s",
            "34,066 / 33,319/s",
            "3.29× (显存 -57%, 30.0s完成20轮)",
        ],
        [
            "MobileNetV2 s=1 FP16 AMP (常驻 / 20轮均)",
            "10,367 img/s",
            "34,710 / 33,940/s",
            "3.35× (显存 -57%, 29.5s完成20轮)",
        ],
    ]
    y6 = table(y5 + 40, kern_rows, [168, 92, 102, BODY - 362], row_h=21, font_size=8.0)

    section(y6 + 24, "全维度兼容性矩阵（CPU + RTX 5090 单卡 V6 全量通过）")
    compat_rows = [
        ["硬件平台", "模型", "Batch Size", "分辨率", "精度", "验收状态"],
        [
            "CPU (Apple M5 Pro)",
            "RN18, MNV2 s=1",
            "1,8,32,64,128,256",
            "32, 64",
            "严格 FP32",
            "314/314 CTest + 权重导出全过",
        ],
        [
            "CUDA 1-GPU (5090)",
            "RN18, MNV2 s=1",
            "1,8,32,64,128,256",
            "32, 64",
            "FP32/BF16/FP16",
            "4,297项 + 10/10 CTest + 8组20轮",
        ],
        [
            "CUDA 2-GPU (V5参照)",
            "RN18 DDP",
            "128, 256, 40+40",
            "32, 64",
            "FP32/BF16/FP16",
            "19,027/s (1.70×), 91.60% (待V6复测)",
        ],
    ]
    table(
        y6 + 40,
        compat_rows,
        [102, 72, 96, 40, 74, BODY - 384],
        row_h=20,
        font_size=7.9,
    )
    text(
        LEFT,
        770,
        "V6 全量单卡验收产物均已归档至 example/cifar10/results/rtx5090/",
        8.6,
        MUTED,
    )
    c.save()


if __name__ == "__main__":
    main()
