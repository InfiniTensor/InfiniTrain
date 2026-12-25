"""Generate the midterm technical report PDF from repo root (ReportLab, pypdf)."""

import csv
from decimal import Decimal, ROUND_HALF_UP
import gzip
import json
from pathlib import Path
from xml.sax.saxutils import escape

from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    KeepTogether,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)


def rdec(v, places=1):
    q = Decimal("1") if places == 0 else Decimal("1." + "0" * places)
    return Decimal(str(v)).quantize(q, rounding=ROUND_HALF_UP)


fm.registerFont(TTFont("SimSun", "C:/Windows/Fonts/simsun.ttc", subfontIndex=0))
fm.registerFont(TTFont("SimHei", "C:/Windows/Fonts/simhei.ttf"))
fm.registerFontFamily(
    "ReportFont",
    normal="SimSun",
    bold="SimHei",
    italic="SimSun",
    boldItalic="SimHei",
)

OUT_PDF = Path("docs/vision/liuxyv_训练系统赛道_中期报告.pdf")
RESULTS = OUT_PDF.parent / "results"
PAGE_W, PAGE_H = A4
MARGIN_X = 48.0
MARGIN_TOP = 54.0
MARGIN_BOTTOM = 50.0
CONTENT_W = PAGE_W - 2 * MARGIN_X

BLACK = colors.HexColor("#000000")
DARK = colors.HexColor("#222222")
GRAY = colors.HexColor("#555555")
RULE_GRAY = colors.HexColor("#888888")
GRID_GRAY = colors.HexColor("#D0D0D0")
CODE_BORDER = colors.HexColor("#CCCCCC")


class NumberedCanvas(Canvas):
    """Deterministic two-pass canvas that prints 'page / total' in plain grayscale."""

    def __init__(self, *args, **kwargs):
        kwargs["invariant"] = 1
        super().__init__(*args, **kwargs)
        self._saved_page_states = []
        self.setTitle("InfiniTrain 小型视觉模型训练支持中期技术报告")
        self.setAuthor("liuxyv")
        self.setSubject("2026 秋季启元人工智能大赛 训练系统赛道 T2-2-2 中期报告")

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total = len(self._saved_page_states)
        for idx, state in enumerate(self._saved_page_states, start=1):
            self.__dict__.update(state)
            self._draw_running_chrome(idx, total)
            super().showPage()
        super().save()

    def _draw_running_chrome(self, page_no, total_pages):
        self.saveState()
        self.setStrokeColor(RULE_GRAY)
        self.setLineWidth(0.5)
        self.setFillColor(GRAY)
        self.setFont("SimSun", 8.5)

        if page_no > 1:
            y_head = PAGE_H - 36.0
            self.drawString(
                MARGIN_X, y_head + 4.0, "InfiniTrain 小型视觉模型训练支持中期技术报告"
            )
            self.drawRightString(
                PAGE_W - MARGIN_X, y_head + 4.0, "训练系统赛道 · T2-2-2 · liuxyv"
            )
            self.line(MARGIN_X, y_head, PAGE_W - MARGIN_X, y_head)

        y_foot = 34.0
        self.line(MARGIN_X, y_foot + 10.0, PAGE_W - MARGIN_X, y_foot + 10.0)
        self.drawString(
            MARGIN_X,
            y_foot - 1.0,
            "2026 秋季启元人工智能大赛 · 训练系统赛道（2026-12-25）",
        )
        self.drawRightString(
            PAGE_W - MARGIN_X, y_foot - 1.0, f"第 {page_no} 页 / 共 {total_pages} 页"
        )
        self.restoreState()


ST_TITLE = ParagraphStyle(
    "Title",
    fontName="SimHei",
    fontSize=16.5,
    leading=23,
    alignment=TA_CENTER,
    textColor=BLACK,
    spaceAfter=6,
)
ST_META = ParagraphStyle(
    "Meta",
    fontName="SimSun",
    fontSize=9.5,
    leading=14.5,
    alignment=TA_CENTER,
    textColor=DARK,
    spaceAfter=2,
)
ST_H1 = ParagraphStyle(
    "H1",
    fontName="SimHei",
    fontSize=12.5,
    leading=18,
    alignment=TA_LEFT,
    textColor=BLACK,
    spaceBefore=12,
    spaceAfter=5,
    keepWithNext=1,
)
ST_H2 = ParagraphStyle(
    "H2",
    fontName="SimHei",
    fontSize=10.8,
    leading=15.5,
    alignment=TA_LEFT,
    textColor=BLACK,
    spaceBefore=8,
    spaceAfter=4,
    keepWithNext=1,
)
ST_BODY = ParagraphStyle(
    "Body",
    fontName="SimSun",
    fontSize=9.6,
    leading=15.2,
    alignment=TA_LEFT,
    textColor=DARK,
    firstLineIndent=19.2,
    spaceAfter=4,
    wordWrap="CJK",
)
ST_BULLET = ParagraphStyle(
    "Bullet",
    fontName="SimSun",
    fontSize=9.6,
    leading=15.0,
    alignment=TA_LEFT,
    textColor=DARK,
    leftIndent=14,
    firstLineIndent=0,
    spaceAfter=3.5,
    wordWrap="CJK",
)
ST_NOTE = ParagraphStyle(
    "Note",
    fontName="SimSun",
    fontSize=8.6,
    leading=13.2,
    alignment=TA_LEFT,
    textColor=GRAY,
    spaceBefore=2,
    spaceAfter=5,
    wordWrap="CJK",
)
ST_CAPTION = ParagraphStyle(
    "Caption",
    fontName="SimHei",
    fontSize=9.0,
    leading=13.5,
    alignment=TA_CENTER,
    textColor=BLACK,
    spaceBefore=5,
    spaceAfter=3.5,
    keepWithNext=1,
)
ST_FIG_CAP = ParagraphStyle(
    "FigCaption",
    fontName="SimHei",
    fontSize=9.0,
    leading=13.5,
    alignment=TA_CENTER,
    textColor=BLACK,
    spaceBefore=3,
    spaceAfter=7,
)
ST_CELL_L = ParagraphStyle(
    "CellL",
    fontName="SimSun",
    fontSize=8.3,
    leading=11.5,
    alignment=TA_LEFT,
    textColor=DARK,
    wordWrap="CJK",
)
ST_CELL_C = ParagraphStyle(
    "CellC",
    fontName="SimSun",
    fontSize=8.3,
    leading=11.5,
    alignment=TA_CENTER,
    textColor=DARK,
    wordWrap="CJK",
)
ST_HEAD_L = ParagraphStyle(
    "HeadL",
    fontName="SimHei",
    fontSize=8.4,
    leading=11.5,
    alignment=TA_LEFT,
    textColor=BLACK,
    wordWrap="CJK",
)
ST_HEAD_C = ParagraphStyle(
    "HeadC",
    fontName="SimHei",
    fontSize=8.4,
    leading=11.5,
    alignment=TA_CENTER,
    textColor=BLACK,
    wordWrap="CJK",
)
ST_CODE = ParagraphStyle(
    "Code",
    fontName="Courier",
    fontSize=7.8,
    leading=10.8,
    alignment=TA_LEFT,
    textColor=DARK,
)


class HorizontalRule(Flowable):
    def __init__(self, width=CONTENT_W, thickness=0.8, color=BLACK, space_after=8):
        super().__init__()
        self.width = width
        self.thickness = thickness
        self.color = color
        self.height = space_after

    def draw(self):
        self.canv.saveState()
        self.canv.setStrokeColor(self.color)
        self.canv.setLineWidth(self.thickness)
        self.canv.line(0, self.height - 2, self.width, self.height - 2)
        self.canv.restoreState()


class ConvergenceFigure(Flowable):
    """Monochrome 2-panel 20-epoch accuracy & loss curves on RTX 5090."""

    def __init__(self, rn_epochs, mb_epochs, width=CONTENT_W, height=152):
        super().__init__()
        self.rn = rn_epochs
        self.mb = mb_epochs
        self.width = width
        self.height = height

    def draw(self):
        c = self.canv
        c.saveState()

        # Panel 1 (left): Test Top-1 Accuracy (%)
        self._draw_panel(
            c,
            x0=28,
            y0=24,
            pw=204,
            ph=104,
            title="（a）测试集 Top-1 准确率（%）",
            y_ticks=[30, 50, 70, 90, 100],
            series=[
                (self.rn, "accuracy", BLACK, False, "circle", "ResNet-18 (92.44%)"),
                (self.mb, "accuracy", GRAY, True, "square", "MobileNetV2 (91.50%)"),
            ],
        )

        # Panel 2 (right): Cross-Entropy Loss
        self._draw_panel(
            c,
            x0=276,
            y0=24,
            pw=208,
            ph=104,
            title="（b）训练损失（实线）与测试损失（虚线）",
            y_ticks=[0.0, 0.5, 1.0, 1.5, 2.0],
            series=[
                (self.rn, "train_loss", BLACK, False, "circle", "RN18 训练"),
                (self.rn, "test_loss", BLACK, True, "none", "RN18 测试"),
                (self.mb, "train_loss", GRAY, False, "square", "MBV2 训练"),
                (self.mb, "test_loss", GRAY, True, "none", "MBV2 测试"),
            ],
        )
        c.restoreState()

    def _draw_panel(self, c, x0, y0, pw, ph, title, y_ticks, series):
        y_min, y_max = y_ticks[0], y_ticks[-1]
        c.setFont("SimHei", 8.5)
        c.setFillColor(BLACK)
        c.drawCentredString(x0 + pw / 2, y0 + ph + 14, title)

        # Grid and axes
        c.setFont("SimSun", 7.5)
        for yt in y_ticks:
            yp = y0 + ph * (yt - y_min) / (y_max - y_min)
            c.setStrokeColor(BLACK if yt == y_min else GRID_GRAY)
            c.setLineWidth(0.6 if yt == y_min else 0.4)
            c.line(x0, yp, x0 + pw, yp)
            c.setFillColor(DARK)
            label = f"{yt:.1f}" if isinstance(yt, float) else str(yt)
            c.drawRightString(x0 - 4, yp - 2.5, label)

        c.setStrokeColor(BLACK)
        c.setLineWidth(0.6)
        c.line(x0, y0, x0, y0 + ph)

        for ep in (1, 5, 10, 15, 20):
            xp = x0 + pw * (ep - 1) / 19.0
            c.line(xp, y0, xp, y0 - 2.5)
            c.setFillColor(DARK)
            c.drawCentredString(xp, y0 - 10.5, str(ep))
        c.drawCentredString(x0 + pw / 2, y0 - 20.0, "训练轮次（Epoch）")

        # Curves
        for data, key, col, dashed, marker, _ in series:
            pts = []
            for item in data:
                xp = x0 + pw * (item["epoch"] - 1) / 19.0
                val = max(y_min, min(y_max, float(item[key])))
                yp = y0 + ph * (val - y_min) / (y_max - y_min)
                pts.append((xp, yp))
            c.saveState()
            c.setStrokeColor(col)
            c.setFillColor(col)
            c.setLineWidth(1.1)
            if dashed:
                c.setDash(3, 2)
            for p1, p2 in zip(pts, pts[1:]):
                c.line(p1[0], p1[1], p2[0], p2[1])
            c.setDash()
            for idx_p, (px, py) in enumerate(pts):
                if idx_p not in (0, 4, 9, 14, 19):
                    continue
                if marker == "circle":
                    c.circle(px, py, 1.7, fill=1, stroke=0)
                elif marker == "square":
                    c.setFillColor(colors.white)
                    c.rect(px - 1.6, py - 1.6, 3.2, 3.2, fill=1, stroke=1)
                    c.setFillColor(col)
            c.restoreState()

        # Compact legend inside top-right/bottom-right depending on curve direction
        is_acc = y_max > 10
        leg_x = x0 + pw - 96 if is_acc else x0 + pw - 114
        leg_y = y0 + 10 if is_acc else y0 + ph - 11 * len(series) - 2
        c.saveState()
        c.setFillColor(colors.white)
        c.setStrokeColor(GRID_GRAY)
        c.setLineWidth(0.4)
        box_w = 92 if is_acc else 110
        box_h = 10.5 * len(series) + 4
        c.rect(leg_x, leg_y, box_w, box_h, fill=1, stroke=1)
        c.setFont("SimSun", 7.3)
        for idx_s, (_, _, col, dashed, marker, label) in enumerate(series):
            ly = leg_y + box_h - 8.5 - idx_s * 10.5
            c.setStrokeColor(col)
            c.setLineWidth(1.1)
            if dashed:
                c.setDash(2.5, 1.8)
            else:
                c.setDash()
            c.line(leg_x + 4, ly + 2, leg_x + 18, ly + 2)
            c.setDash()
            if marker == "circle":
                c.setFillColor(col)
                c.circle(leg_x + 11, ly + 2, 1.5, fill=1, stroke=0)
            elif marker == "square":
                c.setFillColor(colors.white)
                c.rect(leg_x + 9.5, ly + 0.5, 3.0, 3.0, fill=1, stroke=1)
            c.setFillColor(DARK)
            c.drawString(leg_x + 22, ly - 0.5, label)
        c.restoreState()


class Steps10Figure(Flowable):
    """Monochrome 10-step relative loss deviation chart on RTX 5090."""

    def __init__(self, rn_rel_pct, mb_rel_pct, width=CONTENT_W, height=132):
        super().__init__()
        self.rn = rn_rel_pct
        self.mb = mb_rel_pct
        self.width = width
        self.height = height

    def draw(self):
        c = self.canv
        c.saveState()
        x0, y0, pw, ph = 38.0, 24.0, CONTENT_W - 56.0, 92.0
        y_max = 5.0

        c.setFont("SimSun", 7.5)
        for yt in range(0, 6):
            yp = y0 + ph * yt / y_max
            c.setStrokeColor(BLACK if yt == 0 else GRID_GRAY)
            c.setLineWidth(0.6 if yt == 0 else 0.4)
            c.line(x0, yp, x0 + pw, yp)
            c.setFillColor(DARK)
            c.drawRightString(x0 - 5, yp - 2.5, f"{yt}.0%")

        c.setStrokeColor(BLACK)
        c.setLineWidth(0.6)
        c.line(x0, y0, x0, y0 + ph)

        # 1.0% threshold dotted line
        y_thr = y0 + ph * 1.0 / y_max
        c.saveState()
        c.setStrokeColor(DARK)
        c.setLineWidth(0.7)
        c.setDash(2, 2)
        c.line(x0, y_thr, x0 + pw, y_thr)
        c.restoreState()
        c.setFillColor(GRAY)
        c.drawString(x0 + 5, y_thr + 2.5, "1.0% 相对偏差门槛")

        for step in range(1, 11):
            xp = x0 + pw * (step - 1) / 9.0
            c.line(xp, y0, xp, y0 - 2.5)
            c.setFillColor(DARK)
            c.drawCentredString(xp, y0 - 10.5, f"Step {step}")

        for vals, col, dashed, marker in [
            (self.rn, BLACK, False, "circle"),
            (self.mb, GRAY, True, "square"),
        ]:
            pts = [
                (x0 + pw * i / 9.0, y0 + ph * min(y_max, v) / y_max)
                for i, v in enumerate(vals)
            ]
            c.saveState()
            c.setStrokeColor(col)
            c.setFillColor(col)
            c.setLineWidth(1.2)
            if dashed:
                c.setDash(3.5, 2)
            for p1, p2 in zip(pts, pts[1:]):
                c.line(p1[0], p1[1], p2[0], p2[1])
            c.setDash()
            for px, py in pts:
                if marker == "circle":
                    c.circle(px, py, 1.9, fill=1, stroke=0)
                else:
                    c.setFillColor(colors.white)
                    c.rect(px - 1.8, py - 1.8, 3.6, 3.6, fill=1, stroke=1)
                    c.setFillColor(col)
            c.restoreState()

        # Legend
        lx, ly = x0 + 8, y0 + ph - 26
        c.setFillColor(colors.white)
        c.setStrokeColor(GRID_GRAY)
        c.setLineWidth(0.4)
        c.rect(lx, ly, 198, 22, fill=1, stroke=1)
        c.setFont("SimSun", 7.5)
        c.setStrokeColor(BLACK)
        c.setLineWidth(1.2)
        c.line(lx + 5, ly + 15, lx + 20, ly + 15)
        c.setFillColor(BLACK)
        c.circle(lx + 12.5, ly + 15, 1.8, fill=1, stroke=0)
        c.drawString(
            lx + 25, ly + 12.5, f"ResNet-18（峰值 {max(self.rn):.3f}%，12/12 通过）"
        )

        c.setStrokeColor(GRAY)
        c.setDash(3, 2)
        c.line(lx + 5, ly + 5.5, lx + 20, ly + 5.5)
        c.setDash()
        c.setFillColor(colors.white)
        c.rect(lx + 10.7, ly + 3.7, 3.6, 3.6, fill=1, stroke=1)
        c.setFillColor(DARK)
        c.drawString(
            lx + 25,
            ly + 3.0,
            f"MobileNetV2（峰值 {max(self.mb):.3f}%，Step 6/10 超标）",
        )
        c.restoreState()


def P(text, style=ST_BODY):
    return Paragraph(escape(str(text)), style)


def B(label, text):
    html = f"<b>{escape(str(label))}</b>：{escape(str(text))}"
    return Paragraph(html, ST_BULLET)


def make_three_line_table(caption, widths, rows, left_cols=(0,), keep=True):
    total_w = sum(widths)
    scale = CONTENT_W / total_w
    col_widths = [w * scale for w in widths]

    formatted = []
    for r_idx, row in enumerate(rows):
        cells = []
        for c_idx, val in enumerate(row):
            if r_idx == 0:
                st = ST_HEAD_L if c_idx in left_cols else ST_HEAD_C
            else:
                st = ST_CELL_L if c_idx in left_cols else ST_CELL_C
            cells.append(Paragraph(escape(str(val)), st))
        formatted.append(cells)

    tbl = Table(formatted, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("LINEABOVE", (0, 0), (-1, 0), 1.0, BLACK),
                ("LINEBELOW", (0, 0), (-1, 0), 0.6, BLACK),
                ("LINEBELOW", (0, -1), (-1, -1), 1.0, BLACK),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3.2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
                ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
            ]
        )
    )
    cap = Paragraph(escape(caption), ST_CAPTION)
    block = [cap, tbl, Spacer(1, 5)]
    return [KeepTogether(block)] if keep else block


def make_code_block(code_text):
    pre = Preformatted(code_text.strip(), ST_CODE)
    box = Table([[pre]], colWidths=[CONTENT_W])
    box.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (-1, -1), 0.5, CODE_BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return KeepTogether([Spacer(1, 2), box, Spacer(1, 5)])


def load_step1_quantiles(csv_gz_name):
    grouped = {}
    with gzip.open(RESULTS / csv_gz_name, "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["stage"] == "step1":
                grouped.setdefault((row["model"], row["category"]), []).append(row)
    summary = {}
    for (model, cat), items in grouped.items():
        metric_key = "rel_l2" if "grad" in cat else "max_abs"
        worst = max(items, key=lambda r: float(r[metric_key]))
        passed = sum(1 for r in items if r["passed"] == "True")
        summary[(model, cat)] = (passed, len(items), worst)
    return summary


def load_steps10_rel_pct(csv_gz_name):
    out = {"resnet18": [], "mobilenetv2": []}
    with gzip.open(RESULTS / csv_gz_name, "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["stage"] == "steps10" and row["tensor"].startswith("step_"):
                out[row["model"]].append((row["tensor"], float(row["rel_l2"]) * 100.0))
    return {
        k: [v for _, v in sorted(items, key=lambda x: x[0])] for k, items in out.items()
    }


def build_report():
    audit_doc = json.loads((RESULTS / "audit.json").read_text(encoding="utf-8"))
    rtx_bm = json.loads(
        (RESULTS / "rtx5090_benchmarks_and_amp.json").read_text(encoding="utf-8")
    )
    rtx_tr = json.loads(
        (RESULTS / "rtx5090_training_20ep.json").read_text(encoding="utf-8")
    )
    rtx_pr = json.loads(
        (RESULTS / "rtx5090_operator_profiles.json").read_text(encoding="utf-8")
    )
    ddp_vs = json.loads(
        (RESULTS / "rtx5090_ddp_verification_and_scaling.json").read_text(
            encoding="utf-8"
        )
    )
    ddp_tr = json.loads(
        (RESULTS / "rtx5090_ddp_training_20ep.json").read_text(encoding="utf-8")
    )
    ddp_pr = json.loads(
        (RESULTS / "rtx5090_ddp_profiles.json").read_text(encoding="utf-8")
    )
    bn_probe = json.loads((RESULTS / "bn_bias.json").read_text(encoding="utf-8"))
    cpu_tp = json.loads((RESULTS / "cpu_throughput.json").read_text(encoding="utf-8"))

    n_audit_groups = len(audit_doc)
    n_audit_records = sum(v["checks"] for v in audit_doc.values())
    step1_gpu = load_step1_quantiles("rtx5090_cudnn_metrics.csv.gz")
    step1_cpu = load_step1_quantiles("cpu_metrics.csv.gz")
    steps10_gpu = load_steps10_rel_pct("rtx5090_cudnn_metrics.csv.gz")

    story = []

    # ------------------------------------------------------------------
    # Title Header
    # ------------------------------------------------------------------
    story.append(P("InfiniTrain 小型视觉模型训练支持中期技术报告", ST_TITLE))
    story.append(
        P("2026 秋季启元人工智能大赛 · 训练系统赛道（赛题编号：T2-2-2）", ST_META)
    )
    story.append(
        P(
            "参赛队伍 / GitHub ID：liuxyv    开发分支：2026-fall-liuxyv-T2-2-2（基线 bf8d208）    日期：2026-12-25",
            ST_META,
        )
    )
    story.append(Spacer(1, 4))
    story.append(HorizontalRule())

    # ------------------------------------------------------------------
    # Section 1: Overview & Current Status
    # ------------------------------------------------------------------
    story.append(P("1. 任务概述与阶段进展", ST_H1))
    story.append(
        P(
            "本赛题要求在不依赖外部深度学习框架参与运行时计算的前提下，为 InfiniTrain 补齐小型卷积视觉模型所需的 CPU 与 CUDA 前反向算子、自动求导节点、Module 参数与缓冲区（Buffer）管理、检查点保存与恢复以及双卡分布式数据并行（2-GPU DDP）训练能力，并在 CIFAR-10 数据集上完成 ResNet-18 与 MobileNetV2（width_mult = 1.0）的训练验证、数值对齐和吞吐评测。训练与评估进程全部由原生 C++20/CUDA 实现，Python 脚本仅用于离线生成 PyTorch 对拍参考值、双向转换权重文件及采集同配置基线。外部开源项目与论文参考已登记于仓库根目录 REFERENCE.md。"
        )
    )
    story.append(
        P(
            "截至中期节点，已在赛题指定目标硬件 NVIDIA GeForce RTX 5090（sm_120，32 GiB，CUDA 13.1，cuDNN 9.17）单卡与物理 2×RTX 5090（NCCL 2.28.9）双卡环境完成功能、收敛与性能测试，并在 Tesla T4（sm_75）、Intel Xeon Platinum 8358P 与本地 Core i5-12400 CPU 环境完成了回归测试。核心指标完成情况汇总如表 1 所示。"
        )
    )

    runs5090 = rtx_tr["infinitrain_20ep_runs"]
    chk_ddp = ddp_vs["ddp_correctness"]["official_check_ddp"]
    sc_sum = ddp_vs["scaling_summary"]
    story.extend(
        make_three_line_table(
            "表 1：中期阶段各项验收指标完成情况汇总",
            [106, 110, 141, 142],
            [
                [
                    "验收维度",
                    "赛题要求 / 参考门线",
                    "ResNet-18 实测结果",
                    "MobileNetV2（1.0）实测结果",
                ],
                [
                    "单算子对齐（5 组环境）",
                    "CPU + CUDA 前反向通过",
                    "60 / 60 通过（max<=1.43e-5）",
                    "60 / 60 通过（rel<=3.27e-7）",
                ],
                [
                    "28 场景模型矩阵（CUDA）",
                    "单步 / 十步 / 多批量分辨率",
                    "14 / 14 全过（十步峰值 0.514%）",
                    "6 / 14（评估 6/6 过，训练态余偏差）",
                ],
                [
                    "28 场景模型矩阵（CPU）",
                    "CPU 与 CUDA 同时对照",
                    "4 / 14（i5）/ 3 / 14（Xeon）",
                    "3 / 14（前向/损失/BN 过，梯度超标）",
                ],
                [
                    "5090 20 轮收敛（增强）",
                    "RN18 >= 80%，MBV2 >= 70%",
                    f"FP32 {runs5090['rn18_fp32_aug']['final_epoch']['accuracy']:.2f}% / BF16 {runs5090['rn18_bf16_aug']['final_epoch']['accuracy']:.2f}%",
                    f"FP32 {runs5090['mbv2_fp32_aug']['final_epoch']['accuracy']:.2f}% / FP16 {runs5090['mbv2_fp16_aug']['final_epoch']['accuracy']:.2f}%",
                ],
                [
                    "5090 20 轮（无增强）",
                    "RN18 >= 75%，MBV2 >= 65%",
                    f"FP32 {runs5090['rn18_fp32_noaug']['final_epoch']['accuracy']:.2f}%（增强 +5.82 pp）",
                    f"FP32 {runs5090['mbv2_fp32_noaug']['final_epoch']['accuracy']:.2f}%（增强 +2.05 pp）",
                ],
                [
                    "5090 单卡吞吐（vs PT）",
                    "cuDNN >= 60%，自研 >= 25%",
                    "cuDNN 100.3%–115.8%（确定性 86.6%+）",
                    "auto 78.1%–137.7%，自研 60.2%+",
                ],
                [
                    "断点续训与权重互通",
                    "逐元素一致 / 曲线连续",
                    "50k 单/双卡 SHA-256 逐字节一致",
                    "262 张量往返准确率差 0.0",
                ],
                [
                    "2×5090 DDP 梯度与分片",
                    "50k 无重叠，梯度 <= 1e-5",
                    f"Eval {chk_ddp['resnet18']['eval_rank0']['max_abs']:.2e} / Train 0.0",
                    f"Eval {chk_ddp['mobilenetv2']['eval_rank0']['max_abs']:.2e} / Train 0.0",
                ],
                [
                    "2×5090 DDP 扩展加速比",
                    "双卡相对单卡 >= 1.50×",
                    f"1.41×–1.95×（峰值 {sc_sum['peak_2gpu_throughput_img_s']:,.0f} img/s）",
                    "1.56×–1.93×（全模型 23/24 >= 1.50×）",
                ],
            ],
            left_cols=(0, 1),
        )
    )

    # ------------------------------------------------------------------
    # Section 2: System Design & Implementation
    # ------------------------------------------------------------------
    story.append(P("2. 系统设计与框架改动", ST_H1))
    story.append(P("2.1 视觉算子与自动求导实现", ST_H2))
    story.append(
        P(
            "新增算子均通过 infini_train::autograd::Function 与 Dispatcher 注册 CPU 和 CUDA 前反向核函数。非连续张量在算子入口统一调用 Contiguous() 转为连续 NCHW 布局；反向上下文根据 needs_input_grad 按需保存输入或卷积核以减少激活显存占用。"
        )
    )
    story.append(
        B(
            "Conv2d（CPU / cuDNN / 无 cuDNN 自研核）",
            "支持 stride、padding、可选 bias 与 groups（dilation=1），覆盖标准卷积、1×1 逐点卷积、一般分组卷积与 groups = in_channels 逐通道卷积。CPU 侧采用分组 im2col/col2im 配合 Eigen 矩阵乘及 3×3 逐通道直接循环。CUDA cuDNN 侧在 FP32 下强制启用 CUDNN_FMA_MATH 屏蔽 TF32 舍入，在 FP16/BF16 下启用 CUDNN_TENSOR_OP_MATH 并接入 cudnnFindConvolution*AlgorithmEx 自动调优器，工作区上限按显存自动缩放（<=17 GiB 取 total/4 上限 1,024 MiB；>17 GiB 取 total/8 上限 4,096 MiB，32 GiB RTX 5090 实得 4,018.7 MiB）。无 cuDNN 自研侧包含三类核函数：1×1 紧致卷积直接派发 cublasGemmStridedBatchedEx；3×3 逐通道卷积使用无原子加的专用前反向 CUDA 核（auto 模式下默认启用该快速路径）；3×3 s1p1 标准卷积独立实现了前向、dX、dW 三向 Winograd F(2×2, 3×3) 核函数（FP32 变换域上限 320 MiB，超限自动回退至 64 MiB 分块 im2col + cuBLAS GEMM）。",
        )
    )
    story.append(
        B(
            "BatchNorm2d",
            "对每通道 M = N×H×W 个样本，训练态使用批均值与有偏方差归一化，并按无偏方差 M/(M-1)·var 更新 running_mean 与 running_var；评估态读取冻结的运行统计量。反向在训练态完整计入批均值与方差的耦合梯度项，评估态按固定缩放系数回传。CUDA 默认启用 cuDNN 前反向（mode=3），实现按设备描述符缓存，并在尝试 SPATIAL_PERSISTENT 前异步备份统计量，若不支持则恢复统计量并回退至 SPATIAL。",
        )
    )
    story.append(
        B(
            "激活、池化、展平与既有算子复用",
            "ReLU 与 ReLU6 分别在 (0, +inf) 与 (0, 6) 区间透传梯度，折点导数取 0；MaxPool2d 填充 -inf 并保存 int64 最大值索引供反向收集；AdaptiveAvgPool2d 同时实现 (1, 1) 全局均值池化快速路径与 floor/ceil 通用窗口划分；Flatten 在反向还原输入形状。残差加法、Linear 与 CrossEntropyLoss 复用框架既有实现，修复了 nn::Sequential::Forward 原地改写调用方输入向量导致残差支路被覆盖的缺陷，并补充了 Linear 半精度前反向与 CPU 交叉熵防下溢 log-sum-exp 计算。",
        )
    )

    story.append(P("2.2 网络结构配置（ResNet-18 与 MobileNetV2）", ST_H2))
    story.append(
        P(
            "赛题规定了两个网络的模块组成，但未限定 32×32 输入下的首层卷积核与下采样位置。工程中采用常见 CIFAR 适配方案，并将结构参数写入 example/cifar10/arch_config.json 供 C++ 与 Python 脚本共用（见表 2）。其中 ResNet-18 首层改为 3×3 s1p1 且去除首层 MaxPool，总可训练参数 11,173,962（另含 20 组共 40 个 BN 缓冲区）；MobileNetV2（width_mult = 1.0）将首层与第二倒残差阶段步长设为 1，使全局池化前保持 4×4 空间尺寸（避免 batch_size = 1 训练时 1×1 空间维导致无偏方差除零），总可训练参数 2,236,682（另含 52 组共 104 个 BN 缓冲区）。"
        )
    )
    story.extend(
        make_three_line_table(
            "表 2：ResNet-18 与 MobileNetV2（width_mult = 1.0）层级结构及输出形状（3×32×32 输入）",
            [82, 130, 145, 142],
            [
                ["网络", "阶段 / 模块", "块配置与步长", "输出形状（省略批维 N）"],
                [
                    "ResNet-18",
                    "Stem（conv1+bn1+relu）",
                    "3×3 Conv, s=1, p=1, 无偏置, 无 MaxPool",
                    "64 × 32 × 32",
                ],
                [
                    "ResNet-18",
                    "layer1 .. layer4",
                    "4 组×2 BasicBlock；layer2/3/4 首块 s=2 + 1×1 投影",
                    "64×32² -> 128×16² -> 256×8² -> 512×4²",
                ],
                [
                    "ResNet-18",
                    "avgpool -> flatten -> fc",
                    "AdaptiveAvgPool2d(1,1) -> Linear(512, 10)",
                    "512 × 1 × 1 -> 512 -> 10",
                ],
                [
                    "MobileNetV2",
                    "features.0 .. features.3",
                    "Stem 3×3 s=1；(t=1,c=16,n=1,s=1)；(t=6,c=24,n=2,s=1)",
                    "32×32² -> 16×32² -> 24×32²",
                ],
                [
                    "MobileNetV2",
                    "features.4 .. features.13",
                    "(6,32,3,s=2)；(6,64,4,s=2)；(6,96,3,s=1)",
                    "32×16² -> 64×8² -> 96×8²",
                ],
                [
                    "MobileNetV2",
                    "features.14 .. features.18",
                    "(6,160,3,s=2)；(6,320,1,s=1)；1×1 Conv-BN-ReLU6",
                    "160×4² -> 320×4² -> 1280×4²",
                ],
                [
                    "MobileNetV2",
                    "avgpool -> classifier",
                    "AdaptiveAvgPool2d(1,1) -> Linear(1280, 10)",
                    "1280 × 1 × 1 -> 1280 -> 10",
                ],
            ],
            left_cols=(0, 1, 2),
        )
    )

    story.append(P("2.3 状态分离、混合精度、断点续训与双卡 DDP 设计", ST_H2))
    story.append(
        P(
            "Module 基类新增递归 Train(bool)/Eval() 与 RegisterBuffer/NamedBuffers，使运行统计量排除在 Parameters() 与优化器更新之外，但随设备迁移和检查点完整保存。SGD 扩展支持耦合权重衰减与动量递推状态保存（momentum=0 时返回空字典兼容既有测试），并新增 CosineAnnealingLR。混合精度（FP16/BF16）在 Function::BackwardPartial 中按前向记录的原始参数类型将梯度自动转回 FP32 主权重，同时让 FP16/BF16 激活直通 cuDNN BatchNorm2d 以消除逐层类型转换开销。"
        )
    )
    story.append(
        P(
            "检查点同时保存模型权重、BN 缓冲区、SGD 动量、学习率调度器、训练进度（轮次、步数、样本偏移、ddp_size）与各进程随机数状态，加载时严格核对种子与并行规模。双卡 DDP 支持 infini_run --nproc_per_node=2 启动：Rank 0 在首步前广播参数与缓冲区；每轮对 50,000 张样本按 i mod W == r 做无重叠确定性切分（单卡各 25,000 张），修复了 cpu/slice.cc 硬编码 float* 导致切片 kINT64 标签越界的问题，反向通过梯度桶与 NCCL AllReduce 同步均值。"
        )
    )

    # ------------------------------------------------------------------
    # Section 3: Alignment & Numerical Verification
    # ------------------------------------------------------------------
    story.append(P("3. 对齐性分析与数值验证", ST_H1))
    story.append(P("3.1 单算子与默认单步数值对齐（含误差分位数统计）", ST_H2))
    story.append(
        P(
            "所有 FP32 对齐实验均关闭 TF32，固定种子 2026，相对 L2 定义为 ||a - b||_2 / (||b||_2 + 1e-12)。验证模式（align、verify_ckpt、ddp_verify_grad）默认启用 INFINITRAIN_DETERMINISTIC=1（切换确定性卷积与 SPATIAL BN），常规训练与测速默认走自动调优路径。19 组单算子用例共 60 项前反向检查在 RTX 5090 四种后端（auto/cudnn/custom/im2col）、T4 三种后端及 Xeon / i5-12400 CPU 上全部 60/60 通过（RTX 5090 上 max_abs <= 1.431e-5，rel_L2 <= 3.265e-7）。"
        )
    )
    story.append(
        P(
            "整模型默认单步（step1：批量 8，3×32×32，训练态）在官方 RTX 5090（绑定同版本 cuDNN 9.17）与四线程 CPU（i5-12400）上的实测误差统计（最大值、均值、分位数 P50/P95/P99 与相对 L2）如表 3 所示。"
        )
    )

    s1_rows = [
        [
            "设备 / 模型",
            "检查项（通过/总数）",
            "门槛",
            "max_abs",
            "mean_abs",
            "p50",
            "p95",
            "p99",
            "rel_L2",
        ]
    ]
    cat_specs = [
        ("logits", "Forward Logits", "1e-3 / 1e-4", "1e-4"),
        ("loss", "CrossEntropyLoss", "1e-5", "1e-5"),
        ("bn_running_stat", "BN Running Stats", "1e-5", "1e-5"),
        ("grad", "参数梯度（最差 rel_L2）", "rel<=1e-3", "rel<=1e-4"),
        ("param_step", "更新后参数（最差 max）", "1e-5", "1e-5"),
    ]
    for dev_tag, dev_label, src_map, is_cuda in [
        ("cuda", "5090", step1_gpu, True),
        ("cpu", "CPU", step1_cpu, False),
    ]:
        for m_key, m_short in [("resnet18", "RN18"), ("mobilenetv2", "MBV2")]:
            for c_base, c_name, tol_gpu, tol_cpu in cat_specs:
                p_cnt, tot_cnt, w = src_map[(m_key, f"{c_base}({dev_tag})")]
                s1_rows.append(
                    [
                        f"{dev_label}·{m_short}",
                        f"{c_name} ({p_cnt}/{tot_cnt})",
                        tol_gpu if is_cuda else tol_cpu,
                        f"{float(w['max_abs']):.2e}",
                        f"{float(w['mean_abs']):.2e}",
                        f"{float(w['p50_abs']):.2e}",
                        f"{float(w['p95_abs']):.2e}",
                        f"{float(w['p99_abs']):.2e}",
                        f"{float(w['rel_l2']):.2e}",
                    ]
                )
    story.extend(
        make_three_line_table(
            "表 3：RTX 5090 CUDA 与四线程 CPU 默认单步（step1）逐类别最差张量误差统计量",
            [56, 108, 56, 46, 46, 46, 46, 46, 49],
            s1_rows,
            left_cols=(0, 1),
            keep=False,
        )
    )

    story.append(P("3.2 多场景覆盖矩阵（28 场景）、十步损失轨迹与误差归因", ST_H2))
    story.append(
        P(
            "对每个模型测试默认单步、十步连续训练以及批量 {1, 8, 128} × 分辨率 {32, 64} × 模式 {train, eval} 共 14 个场景（双模型合计 28 个场景、7,668 项检查）。表 4 汇总了各平台矩阵结果，图 1 给出了 RTX 5090 上连续 10 步训练每步损失相对 PyTorch 的偏差曲线。"
        )
    )

    mat_rows = [
        [
            "运行环境与配置",
            "ResNet-18 场景",
            "MobileNetV2 场景",
            "总通过场景",
            "通过项 / 7,668",
            "RN18 十步峰值",
            "MBV2 十步峰值",
        ]
    ]
    for key, label, rn_s10_s, mb_s10_s in [
        ("rtx5090_cudnn", "RTX 5090 cudnn 确定性", "0.514% (12/12)", "4.400% (10/12)"),
        ("rtx5090_auto", "RTX 5090 auto 确定性", "0.514% (12/12)", "2.192% (9/12)"),
        ("t4_default1024", "Tesla T4 cudnn 确定性", "0.855% (12/12)", "3.991% (8/12)"),
        ("cpu", "CPU i5-12400（4 线程）", "0.765% (12/12)", "4.699% (9/12)"),
        ("cpu_xeon", "CPU Xeon 8358P（4 线程）", "0.929% (12/12)", "5.847% (8/12)"),
    ]:
        a_ent = audit_doc[key]
        m_file = "cpu_matrix.json" if key == "cpu" else f"{key}_matrix.json"
        m_rows = json.loads((RESULTS / m_file).read_text(encoding="utf-8"))["rows"]
        rn_ok = sum(1 for r in m_rows if r["model"] == "resnet18" and r["ok"])
        mb_ok = sum(1 for r in m_rows if r["model"] == "mobilenetv2" and r["ok"])
        mat_rows.append(
            [
                label,
                f"{rn_ok} / 14",
                f"{mb_ok} / 14",
                f"{a_ent['scenarios_passed']} / 28",
                f"{a_ent['checks_passed']:,} ({a_ent['checks_passed']/76.68:.2f}%)",
                rn_s10_s,
                mb_s10_s,
            ]
        )
    story.extend(
        make_three_line_table(
            "表 4：跨设备 28 场景数值对齐覆盖矩阵结果汇总",
            [112, 54, 58, 52, 81, 71, 71],
            mat_rows,
            left_cols=(0,),
        )
    )

    story.append(
        KeepTogether(
            [
                Steps10Figure(steps10_gpu["resnet18"], steps10_gpu["mobilenetv2"]),
                P(
                    "图 1：RTX 5090（cudnn 确定性，FP32）连续 10 步训练逐轮相对损失偏差（固定批量 32，逐步余弦调度）",
                    ST_FIG_CAP,
                ),
            ]
        )
    )

    fp32_b = bn_probe["fp32_train"]
    fp64_b = bn_probe["fp64_train"]
    fp64_e = bn_probe["fp64_eval"]
    story.append(
        P(
            f"未通过项保留原始读数，成因可归纳为两点：（1）在 RTX 5090 cudnn 矩阵中，ResNet-18 全部 14/14 场景（2,170 项，最差 rel_L2 = 2.75e-5）和 MobileNetV2 全部 6/6 评估态场景（2,532 项）均通过，剩余 124 个失败项全部位于 MobileNetV2 训练态。其中 119 项是 17 个倒残差块末端线性投影后的 BN 偏置梯度（max_abs 仅为 2.10e-9 至 3.50e-7）：由于该偏置引入的通道常数会被下一块首层 1×1 卷积映射为新常数并在训练态 BN 减均值时抵消，实测其理论梯度在 FP64 训练态下仅为 {fp64_b['max_abs_bias_gradient']:.2e}（扰动 +0.125 后 logits 变化仅 {fp64_b['max_abs_logit_change']:.2e}，而冻结统计评估态为 {fp64_e['max_abs_logit_change']:.2e}；FP32 训练态参考梯度约 {fp32_b['max_abs_bias_gradient']:.2e}），近零参考范数使 1e-8 级归约差异在相对 L2 下放大至 ~1.0；另 3 项为大尺寸下首层 BN 缩放梯度轻微超标（rel_L2 <= 2.11e-3，门槛 1e-3），外加多步累积后第 6、10 步损失偏差超 1%。（2）CPU 四线程下，ResNet-18 在 445 万个激活位置中仅有 1 个零点附近元素与 PyTorch oneDNN 参考的 ReLU 导数开关不同（MobileNetV2 为 12/1,201 万），离线诊断中仅对齐该导数掩码即可使整体梯度相对 L2 从 8.81e-4 / 1.27e-2 降至 2.82e-6 / 7.98e-6；即便仅切换 PyTorch 自身线程数或 oneDNN 开关，其内部梯度相对四线程参考也会出现 56/62 与 155/158 项超出 1e-4。"
        )
    )

    # ------------------------------------------------------------------
    # Section 4: Training Convergence, Checkpoint & 2-GPU DDP
    # ------------------------------------------------------------------
    story.append(P("4. 训练收敛、断点恢复与双卡分布式验证", ST_H1))
    story.append(P("4.1 CIFAR-10 20 轮收敛、混合精度与数据增强对照", ST_H2))
    story.append(
        P(
            "采用 50,000 张训练图像与 10,000 张测试图像，batch_size = 128（每轮 391 步，共 7,820 步），SGD(lr=0.1, momentum=0.9, weight_decay=5e-4) 配按轮 CosineAnnealingLR(T_max=20)，固定种子 2026。表 5 与图 2 给出了官方 RTX 5090 单卡 8 组训练及同机 PyTorch 对照结果（所有配置均以第 20 轮末完整测试集结果报告；T4 单卡 FP32/FP16 亦分别达到 RN18 92.19%/92.41%、MBV2 91.58%/91.89%）。"
        )
    )

    pt5090 = rtx_tr["same_host_pytorch_fp32_20ep"]
    tr_rows = [
        [
            "运行配置（RTX 5090 单卡）",
            "末轮准确率",
            "训练损失",
            "测试损失",
            "累计耗时 (均速)",
            "显存 MB",
            "PyTorch 权重往返（损失差）",
        ]
    ]
    for rk, label in [
        ("rn18_fp32_aug", "ResNet-18 · FP32 · 增强"),
        ("rn18_fp32_noaug", "ResNet-18 · FP32 · 无增强"),
        ("rn18_fp16_aug", "ResNet-18 · FP16 · 增强"),
        ("rn18_bf16_aug", "ResNet-18 · BF16 · 增强"),
        ("mbv2_fp32_aug", "MobileNetV2 · FP32 · 增强"),
        ("mbv2_fp32_noaug", "MobileNetV2 · FP32 · 无增强"),
        ("mbv2_fp16_aug", "MobileNetV2 · FP16 · 增强"),
        ("mbv2_bf16_aug", "MobileNetV2 · BF16 · 增强"),
    ]:
        rv = runs5090[rk]
        fe = rv["final_epoch"]
        rt = rv.get("pytorch_weight_roundtrip")
        rt_str = (
            f"{rt['fp32_tensors_exact']} 一致 ({rt['abs_diff']['test_loss']:.2e})"
            if rt
            else "—（无增强对照）"
        )
        avg_ips = Decimal("1000000") / Decimal(str(rv["epoch_loop_sum_seconds"]))
        tr_rows.append(
            [
                label,
                f"{fe['accuracy']:.2f}%",
                f"{fe['train_loss']:.4f}",
                f"{fe['test_loss']:.4f}",
                f"{rdec(rv['epoch_loop_sum_seconds'], 1)}s ({rdec(avg_ips, 0):,})",
                f"{int(rv['peak_gpu_mem_mb']):,}",
                rt_str,
            ]
        )
    tr_rows.append(
        [
            "同机 PyTorch FP32（RN18 / MBV2）",
            f"{pt5090['resnet18']['final_accuracy_pct']:.2f}% / {pt5090['mobilenetv2']['final_accuracy_pct']:.2f}%",
            "—",
            "—",
            f"{pt5090['resnet18']['total_train_sec']:.1f}s / {pt5090['mobilenetv2']['total_train_sec']:.1f}s",
            "—",
            "同机训练对照基线",
        ]
    )
    story.extend(
        make_three_line_table(
            "表 5：RTX 5090 单卡 20 轮 CIFAR-10 训练收敛与跨框架权重往返复测结果",
            [132, 56, 46, 46, 82, 40, 97],
            tr_rows,
            left_cols=(0,),
        )
    )

    story.append(
        KeepTogether(
            [
                ConvergenceFigure(
                    runs5090["rn18_fp32_aug"]["epochs"],
                    runs5090["mbv2_fp32_aug"]["epochs"],
                ),
                P(
                    "图 2：RTX 5090 单卡 FP32 标准数据增强下 ResNet-18 与 MobileNetV2 的 20 轮收敛曲线",
                    ST_FIG_CAP,
                ),
            ]
        )
    )

    story.append(P("4.2 跨框架权重转换、断点冷启动续训与 2×RTX 5090 双卡 DDP", ST_H2))
    story.append(
        P(
            "权重互通与断点续训：（1）通过 convert_weights.py 对单卡 6 组与双卡 6 组第 20 轮快照做 InfiniTrain <-> PyTorch 双向转换并在 10,000 张测试集上独立复测，全部 102/102（RN18）与 262/262（MBV2）个张量逐值一致，三次评测准确率差均为 0.0，平均损失差为 6.33e-10 至 3.98e-8。（2）除合成数据 2+2 步零误差与 15 张样本按轮/按步冷恢复（第 2/4/8 步及错误 ddp_size 拒绝加载测试）全部通过外，在完整 50,000 张 CIFAR-10 上实测了单卡（step 391 -> 782，全部 6 个文件）与双卡 DDP（step 196 -> 392，全部 7 个文件含双卡各自 RNG 状态）冷启动续训，续训产物与连续不中断训练产物的 SHA-256 逐字节完全一致。"
        )
    )
    story.append(
        P(
            "物理 2×RTX 5090 双卡 DDP 一致性与 20 轮训练：在双进程 check_ddp.py 校验中，两进程各分得 25,000 张样本，跨卡位掩码归约确认并集 50,000、交集 0；训练态（局部 BN 对照两个微批均值）两模型梯度与平均损失最大绝对误差均为 0.0（63/63 与 159/159 项），评估态（冻结 BN，固定直连 GEMM 消除跨批大小算法切换后对照整批 N=8）最大绝对误差分别为 1.01e-7（RN18，62/62）与 9.31e-10（MBV2，158/158），均远低于 1e-5 门槛。6 组双卡 20 轮训练结果见表 6。"
        )
    )

    d_runs = ddp_tr["ddp_2gpu_20ep_runs"]
    ddp_tr_rows = [
        [
            "双卡训练配置（2×RTX 5090）",
            "lr / 总步数",
            "末轮准确率",
            "测试损失",
            "累计耗时 (均速)",
            "相对单卡训练",
            "权重往返（损失差）",
        ]
    ]
    for rk, label in [
        ("2gpu_rn18_fp32_bs64_gbs128", "RN18 · FP32 · 每卡 64 (全局 128)"),
        ("2gpu_rn18_fp32_bs128_gbs256", "RN18 · FP32 · 每卡 128 (全局 256)"),
        ("2gpu_rn18_bf16_bs128_gbs256", "RN18 · BF16 · 每卡 128 (全局 256)"),
        ("2gpu_mbv2_fp32_bs64_gbs128", "MBV2 · FP32 · 每卡 64 (全局 128)"),
        ("2gpu_mbv2_fp32_bs128_gbs256", "MBV2 · FP32 · 每卡 128 (全局 256)"),
        ("2gpu_mbv2_bf16_bs128_gbs256", "MBV2 · BF16 · 每卡 128 (全局 256)"),
    ]:
        rv = d_runs[rk]
        fe = rv["final_epoch"]
        rt = rv["pytorch_weight_roundtrip"]
        d_avg = Decimal("1000000") / Decimal(str(rv["epoch_loop_sum_seconds"]))
        ddp_tr_rows.append(
            [
                label,
                f"{rv['lr']:.1f} / {rv['total_steps']}",
                f"{fe['accuracy']:.2f}%",
                f"{fe['test_loss']:.4f}",
                f"{rdec(rv['epoch_loop_sum_seconds'], 2)}s ({rdec(d_avg, 0):,})",
                f"{rdec(rv['speedup_vs_packed_same_host_1gpu'], 2)}×",
                f"{rt['fp32_tensors_exact']} ({rt['abs_diff']['test_loss']:.2e})",
            ]
        )
    story.extend(
        make_three_line_table(
            "表 6：物理 2×RTX 5090 双卡 DDP 20 轮 CIFAR-10 收敛结果（含主机端在线数据增强耗时）",
            [154, 52, 50, 45, 78, 48, 72],
            ddp_tr_rows,
            left_cols=(0,),
        )
    )

    # ------------------------------------------------------------------
    # Section 5: Performance & Profiling
    # ------------------------------------------------------------------
    story.append(P("5. 吞吐性能评测与算子耗时剖析", ST_H1))
    story.append(P("5.1 RTX 5090 单卡批量扫描、多后端对比与 CPU 基线", ST_H2))
    story.append(
        P(
            "单卡吞吐基准在 RTX 5090 上使用合成输入执行完整训练步（预热 5 步、计时 20 步，InfiniTrain 与同机 PyTorch 交替运行 3 轮取中位数）。表 7 列出了默认 auto 模式下批量 32/64/128/256 在三种精度下的吞吐与显存池峰值。即便开启确定性开关（INFINITRAIN_DETERMINISTIC=1），ResNet-18 FP32 仍达到同配置 PyTorch 的 86.6%–96.5%（4,719–7,493 img/s）。"
        )
    )

    auto_bm = rtx_bm["autotuned_amp_and_backend_3round"]
    bm_rows = [
        [
            "模型 / 批量",
            "FP32 吞吐 (vs PT / MB)",
            "FP16 吞吐 (vs PT / MB)",
            "原生 BF16 吞吐 (vs PT / MB)",
            "自研 custom FP32 (vs im2col)",
        ]
    ]
    for m, label in [("resnet18", "RN18"), ("mobilenetv2", "MBV2")]:
        for i in range(4):
            f32 = auto_bm["float32"][m]["auto"][i]
            f16 = auto_bm["float16"][m]["auto"][i]
            bf16 = auto_bm["bfloat16"][m]["auto"][i]
            cus = auto_bm["float32"][m]["custom"][i]
            im2 = auto_bm["float32"][m]["im2col"][i]
            spd_im = cus["native_median_img_s"] / im2["native_median_img_s"]
            bm_rows.append(
                [
                    f"{label}（bs={f32['batch_size']}）",
                    f"{f32['native_median_img_s']:,.1f} ({f32['native_median_img_s']/f32['torch_median_img_s']*100:.1f}% / {int(f32['native_peak_gpu_mem_mb'])})",
                    f"{f16['native_median_img_s']:,.1f} ({f16['native_median_img_s']/f16['torch_median_img_s']*100:.1f}% / {int(f16['native_peak_gpu_mem_mb'])})",
                    f"{bf16['native_median_img_s']:,.1f} ({bf16['native_median_img_s']/bf16['torch_median_img_s']*100:.1f}% / {int(bf16['native_peak_gpu_mem_mb'])})",
                    f"{cus['native_median_img_s']:,.1f} ({spd_im:.2f}× vs {im2['native_median_img_s']:,.0f})",
                ]
            )
    story.extend(
        make_three_line_table(
            "表 7：RTX 5090 单卡 3 轮中位训练吞吐（img/s）、相对同精度 PyTorch 比值、显存池峰值与自研核消融",
            [68, 108, 108, 108, 107],
            bm_rows,
            left_cols=(0,),
        )
    )

    by_cpu = {(r["model"], r["batch_size"]): r for r in cpu_tp["benchmarks"]}
    story.append(
        P(
            f"无 cuDNN 自研 custom 后端在 RTX 5090 FP32 下达到 5,593–5,953 img/s（RN18，比 im2col 快 1.27×–1.39×）和 5,724–7,083 img/s（MBV2，结合逐通道专用核比 im2col 快 1.85×–2.02×），均远超 25% 参考目标；在 MBV2 半精度下 custom 达 5,422–9,850 img/s（比 im2col 快 1.91×–2.50×），而 RN18 半精度下因 Winograd 变换域固定使用 FP32 矩阵乘防溢出，吞吐低于直接调用 Blackwell Tensor Core GEMM 的 im2col。四线程 CPU 基线方面，i5-12400 在 bs=128 下 RN18 为 {by_cpu[('resnet18', 128)]['native']['images_per_sec']:.1f} img/s（PyTorch 的 {by_cpu[('resnet18', 128)]['throughput_ratio']:.1%}，单轮耗时 1,340.3 s），MBV2 为 {by_cpu[('mobilenetv2', 128)]['native']['images_per_sec']:.1f} img/s（{by_cpu[('mobilenetv2', 128)]['throughput_ratio']:.1%}）；Xeon 8358P 四线程下分别为 23.6–25.8 与 46.2–48.3 img/s。"
        )
    )

    story.append(P("5.2 双卡（2×RTX 5090）扩展性与算子/通信耗时剖析", ST_H2))
    story.append(
        P(
            "双卡合成基准（warmup=5, measure=30, rounds=3，跨卡同步屏障计时）覆盖两模型、三精度、bs=32..256 共 24 组：其中 23/24 组弱扩展加速比达到 >= 1.50×（仅计算量最小的 RN18 FP32 bs=32 为 1.41×），最高弱扩展 1.95×（并行效率 97.45%），同全局批量强扩展最高 1.79×（g256），BF16 双卡峰值吞吐达 43,629.0 img/s。表 8 列出 bs=128/256 的 12 组结果。"
        )
    )

    sc_map = ddp_vs["scaling_3round_1gpu_vs_2gpu"]
    sc_rows = [
        [
            "精度 · 模型 · 每卡批量(全局)",
            "单卡中位 (img/s)",
            "双卡中位 (img/s)",
            "弱扩展 (并行效率)",
            "同全局批量强扩展",
            "相对同机 PT 2 卡",
        ]
    ]
    for dt_key, dt_label in [
        ("float32", "FP32"),
        ("float16", "FP16"),
        ("bfloat16", "BF16"),
    ]:
        for m_key, m_label in [("resnet18", "RN18"), ("mobilenetv2", "MBV2")]:
            for idx in (2, 3):
                r = sc_map[dt_key][m_key][idx]
                st_val = r["strong_scaling_speedup_at_global_bs"]
                st_s = f"{rdec(st_val, 2)}×" if st_val is not None else "—"
                eff = (
                    Decimal(str(r["native_2gpu_median_img_s"]))
                    / (Decimal(2) * Decimal(str(r["native_1gpu_median_img_s"])))
                    * Decimal(100)
                )
                pt_pct = Decimal(str(r["ratio_native_2gpu_vs_torch_2gpu"])) * Decimal(
                    100
                )
                sc_rows.append(
                    [
                        f"{dt_label} · {m_label} · b{r['per_rank_batch_size']} (g{r['global_batch_size_2gpu']})",
                        f"{r['native_1gpu_median_img_s']:,.1f}",
                        f"{r['native_2gpu_median_img_s']:,.1f}",
                        f"{rdec(r['weak_scaling_speedup_2gpu_vs_1gpu'], 2)}× ({rdec(eff, 1)}%)",
                        st_s,
                        f"{rdec(pt_pct, 1)}%",
                    ]
                )
    story.extend(
        make_three_line_table(
            "表 8：物理 2×RTX 5090 双卡 DDP 3 轮中位吞吐与弱/强扩展加速比（bs = 128 / 256）",
            [134, 70, 70, 86, 69, 70],
            sc_rows,
            left_cols=(0,),
        )
    )

    pr_map = {p["source_file"]: p for p in rtx_pr["profiles"]}
    dp_map = {p["source_file"]: p for p in ddp_pr["cuda_event_multi_rank_profiles"]}
    ns_map = {
        n["source_file"]: n for n in ddp_pr["nsys_2gpu_nccl_and_kernel_summaries"]
    }

    prof_rows = [
        [
            "剖析配置（bs=128, res=32）",
            "10 步设备总耗时",
            "Conv2d 前向",
            "Conv2d 反向",
            "Cast 占比",
            "nsys AllReduce 占比 (次数)",
        ]
    ]
    for fname, label in [
        ("resnet18_auto_float32_bs128_res32.rank0", "单卡 RN18 auto FP32"),
        ("resnet18_auto_bfloat16_bs128_res32.rank0", "单卡 RN18 auto BF16"),
        ("mobilenetv2_auto_bfloat16_bs128_res32.rank0", "单卡 MBV2 auto BF16"),
        ("mobilenetv2_custom_bfloat16_bs128_res32.rank0", "单卡 MBV2 custom BF16"),
    ]:
        p = pr_map[fname]
        ops = {o["name"]: o for o in p["operators"]}
        ca = ops.get("Cast", {}).get("device_pct", 0.0)
        prof_rows.append(
            [
                label,
                f"{p['total_device_us']/1000:.1f} ms",
                f"{ops['Conv2dForward']['device_total_us']/1000:.1f} ms",
                f"{ops['Conv2dBackward']['device_total_us']/1000:.1f} ms",
                f"{ca:.1f}%",
                "—（单卡）",
            ]
        )
    for ef, nf, label in [
        (
            "2gpu_resnet18_cudnn_float32_bs128.rank0",
            "2gpu_resnet18_float32_nsys.txt",
            "双卡 RN18 cudnn FP32",
        ),
        (
            "2gpu_resnet18_cudnn_bfloat16_bs128.rank0",
            "2gpu_resnet18_bfloat16_nsys.txt",
            "双卡 RN18 cudnn BF16",
        ),
        (
            "2gpu_mobilenetv2_cudnn_float32_bs128.rank0",
            "2gpu_mobilenetv2_float32_nsys.txt",
            "双卡 MBV2 cudnn FP32",
        ),
        (
            "2gpu_mobilenetv2_auto_bfloat16_bs128.rank0",
            "2gpu_mobilenetv2_bfloat16_nsys.txt",
            "双卡 MBV2 auto BF16",
        ),
    ]:
        p = dp_map[ef]
        ops = {o["name"]: o for o in p["operators"]}
        ca = ops.get("Cast", {}).get("device_pct", 0.0)
        ar = ns_map[nf]["nccl_allreduce_kernel"]
        prof_rows.append(
            [
                label,
                f"{p['total_device_us']/1000:.1f} ms",
                f"{ops['Conv2dForward']['device_total_us']/1000:.1f} ms",
                f"{ops['Conv2dBackward']['device_total_us']/1000:.1f} ms",
                f"{ca:.1f}%",
                f"{ar['time_pct']:.1f}% ({ar['instances']} 次, 中位 {ar['median_ns']/1e3:.0f}us)",
            ]
        )
    story.extend(
        make_three_line_table(
            "表 9：单卡与双卡 CUDA Event 算子耗时（10 步）及 nsys NCCL AllReduce 通信占比（20 步）",
            [114, 68, 62, 62, 50, 143],
            prof_rows,
            left_cols=(0,),
        )
    )
    story.append(
        P(
            "剖析结果表明：启用 BatchNorm2d 半精度直通后，单/双卡半精度下 Cast 占比控制在 2.6%–3.9%；双卡 PCIe NODE 拓扑下，BF16 计算时间大幅缩短而梯度桶仍传输 FP32 梯度，使 ncclDevKernel_AllReduce_Sum_f32_RING_LL 占比从 FP32 的 3.9%–14.1% 升至 25.8%–27.6%，解释了 BF16 弱扩展效率与 FP32 的差异。"
        )
    )

    # ------------------------------------------------------------------
    # Section 6: Quality Gates, Remaining Work & Reproducibility
    # ------------------------------------------------------------------
    story.append(P("6. 代码质量检查、后续计划与复现说明", ST_H1))
    story.append(
        P(
            f"测试与静态检查：2×RTX 5090 CUDA CTest 共 368 项，348 项通过、20 项按条件跳过、0 项失败（含 DdpVisionCUDA.TwoGpuEquivalence 实机通过及 GPT-2/LLaMA-3/MNIST 回归测试无破坏）；Xeon Linux 纯 CPU 构建 CTest 为 322/342 通过、0 失败；-DUSE_CUDNN=OFF 纯自研核构建 Conv2d 测试 9/10 通过、0 失败；Python 单元测试 35/35 通过；离线审计脚本 audit_results.py 校验全部 {n_audit_groups} 组矩阵共 {n_audit_records:,} 条记录无误。上游 CI 静态门禁全量通过：clang-format 16.0.6（376 文件）、black（39 文件及本渲染脚本）、clang-tidy 18.1.3 + InfiniTrainTidy.so（223 编译单元零警告）与 IWYU 0.21（199 翻译单元零诊断）。"
        )
    )
    story.append(
        P(
            "后续迭代计划：（1）提交初始 PR 并跟进维护者代码评审意见，按上游规范持续打磨接口与实现；（2）针对第 3.2 节中 MobileNetV2 训练态首层 BN 缩放梯度与十步损失残差，逐层比对 cuDNN 逐通道卷积与 BN 归约路径，同时改进 CPU 卷积累加精度以降低 ReLU/ReLU6 边界导数翻转率；（3）评估混合精度 DDP 下的低精度梯度通信以进一步降低双卡 PCIe AllReduce 占比。"
        )
    )
    story.append(
        P(
            "核心构建与复现命令（从仓库根目录执行，详见 MIDTERM.md 与 example/cifar10/README.md）："
        )
    )
    story.append(make_code_block("""export NVIDIA_TF32_OVERRIDE=0
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \\
  -DUSE_CUDA=ON -DUSE_CUDNN=ON -DUSE_NCCL=ON -DUSE_OMP=ON -DBUILD_TEST=ON \\
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j"$(nproc)"
ctest --test-dir build --no-tests=error --output-on-failure
python3 scripts/pytorch_ref/prepare_cifar10.py --out data/cifar10
./build/cifar10 --mode=train --device=cuda --model=resnet18 --data_dir=data/cifar10 \\
  --batch_size=128 --epochs=20 --lr=0.1 --momentum=0.9 --weight_decay=5e-4 --seed=2026
bash scripts/vision_match_cudnn.sh \\
  bash scripts/vision_model_matrix.sh cuda build/check_gpu example/cifar10/weights/gpu_ref
python3 -m scripts.pytorch_ref.check_ddp --out build/check_ddp_2gpu"""))

    doc = BaseDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=MARGIN_X,
        rightMargin=MARGIN_X,
        topMargin=MARGIN_TOP,
        bottomMargin=MARGIN_BOTTOM,
        invariant=1,
    )
    frame = Frame(
        MARGIN_X,
        MARGIN_BOTTOM,
        CONTENT_W,
        PAGE_H - MARGIN_TOP - MARGIN_BOTTOM,
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
        id="normal",
    )
    doc.addPageTemplates([PageTemplate(id="report", frames=[frame])])
    doc.build(story, canvasmaker=NumberedCanvas)


if __name__ == "__main__":
    build_report()
    reader = PdfReader(str(OUT_PDF))
    assert 6 <= len(reader.pages) <= 14, len(reader.pages)
    full_text = "\n".join(p.extract_text() or "" for p in reader.pages)
    for token in (
        "训练系统赛道",
        "T2-2-2",
        "ResNet-18",
        "MobileNetV2",
        "92.44%",
        "43,629",
    ):
        assert token in full_text, token
    print(OUT_PDF, f"pages={len(reader.pages)}", f"bytes={OUT_PDF.stat().st_size}")
