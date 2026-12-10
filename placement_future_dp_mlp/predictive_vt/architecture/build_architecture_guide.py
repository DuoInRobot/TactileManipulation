"""Generate editable SVG architecture figures and a Chinese PDF guide from current configs.

Requires reportlab and Windows Microsoft YaHei/Consolas fonts. No model or robot code is run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.graphics import renderPDF, renderSVG
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

NAVY = "#172F46"
MUTED = "#586B7B"
BLUE = "#2563A6"
GREEN = "#087F74"
PURPLE = "#7252A3"
ORANGE = "#B86E20"
PAPER = "#F5F8FB"
BORDER = "#D5DFE8"


def register_fonts():
    pdfmetrics.registerFont(TTFont("CN", "C:/Windows/Fonts/msyh.ttc", subfontIndex=0))
    pdfmetrics.registerFont(TTFont("CNBold", "C:/Windows/Fonts/msyhbd.ttc", subfontIndex=0))
    pdfmetrics.registerFont(TTFont("Code", "C:/Windows/Fonts/consola.ttf"))


class Diagram:
    def __init__(self, title, subtitle, height=1000):
        self.width, self.height = 1440, height
        self.drawing = Drawing(self.width, height)
        self.rect(0, 0, self.width, height, "#FFFFFF", "#FFFFFF", 0)
        self.text(35, 54, title, 30, NAVY, True)
        self.text(35, 87, subtitle, 17, MUTED)

    def text(self, x, y, value, size=18, color=NAVY, bold=False):
        self.drawing.add(
            String(
                x,
                self.height - y,
                value,
                fontName="CNBold" if bold else "CN",
                fontSize=size,
                fillColor=colors.HexColor(color),
            )
        )

    def rect(self, x, y, w, h, fill, stroke=BORDER, radius=12):
        self.drawing.add(
            Rect(
                x,
                self.height - y - h,
                w,
                h,
                rx=radius,
                ry=radius,
                fillColor=colors.HexColor(fill),
                strokeColor=colors.HexColor(stroke),
                strokeWidth=1.3,
            )
        )

    def group(self, x, y, w, h, title, color, fill):
        self.rect(x, y, w, h, fill, color, 16)
        self.text(x + 24, y + 34, title, 22, color, True)

    def box(self, x, y, w, h, title, lines=(), color=BLUE, fill="#FFFFFF", size=17):
        self.rect(x, y, w, h, fill, color)
        self.text(x + 16, y + 29, title, 19, color, True)
        for i, line in enumerate(lines):
            self.text(x + 16, y + 57 + i * 25, line, size)
        for line in (title, *lines):
            actual = pdfmetrics.stringWidth(
                line, "CNBold" if line == title else "CN", 19 if line == title else size
            )
            if actual > w - 28:
                raise ValueError(f"Diagram text overflow: {line!r} ({actual:.1f} > {w - 28})")

    def arrow(self, points, color=BLUE, dashed=False, width=2.1):
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            self.drawing.add(
                Line(
                    x1,
                    self.height - y1,
                    x2,
                    self.height - y2,
                    strokeColor=colors.HexColor(color),
                    strokeWidth=width,
                    strokeDashArray=[7, 5] if dashed else None,
                )
            )
        (x1, y1), (x2, y2) = points[-2:]
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        ux, uy = dx / length, dy / length
        head = [
            (x2, y2),
            (x2 - ux * 10 - uy * 4.5, y2 - uy * 10 + ux * 4.5),
            (x2 - ux * 10 + uy * 4.5, y2 - uy * 10 - ux * 4.5),
        ]
        self.drawing.add(
            Polygon(
                [v for x, y in head for v in (x, self.height - y)],
                fillColor=colors.HexColor(color),
                strokeColor=colors.HexColor(color),
            )
        )


class Guide:
    def __init__(self, path):
        self.width, self.height = landscape(A4)
        self.c = canvas.Canvas(str(path), pagesize=(self.width, self.height))
        self.c.setTitle("预测式视触觉 DP + 单步 Event-RL：模型架构与使用指南")
        self.c.setAuthor("项目实现文档")
        self.page = 0

    def start(self, title, subtitle=""):
        if self.page:
            self.c.showPage()
        self.page += 1
        c = self.c
        c.setFillColor(colors.HexColor("#FFFFFF"))
        c.rect(0, 0, self.width, self.height, stroke=0, fill=1)
        c.setFillColor(colors.HexColor(GREEN))
        c.rect(34, self.height - 35, 30, 4, stroke=0, fill=1)
        self.text(34, 62, title, 23, NAVY, True)
        if subtitle:
            self.text(34, 85, subtitle, 10.5, MUTED)
        c.setStrokeColor(colors.HexColor(BORDER))
        c.line(34, 33, self.width - 34, 33)
        self.text(
            34, self.height - 17, "PREDICTIVE VT  /  EVENT RESIDUAL RL    ·    2026-12-10", 8, MUTED
        )
        self.text(self.width - 75, self.height - 17, f"{self.page:02d} / 08", 9, MUTED)

    def text(self, x, y, value, size=12, color=NAVY, bold=False):
        self.c.setFont("CNBold" if bold else "CN", size)
        self.c.setFillColor(colors.HexColor(color))
        self.c.drawString(x, self.height - y, value)

    def paragraph(self, x, y, width, value, size=12, leading=19, color=NAVY):
        style = ParagraphStyle(
            "guide",
            fontName="CN",
            fontSize=size,
            leading=leading,
            textColor=colors.HexColor(color),
            wordWrap="CJK",
            alignment=TA_LEFT,
        )
        p = Paragraph(value, style)
        _, height = p.wrap(width, 1000)
        if y + height > self.height - 42:
            raise ValueError(f"Guide paragraph overflows page {self.page}: {value[:40]}")
        p.drawOn(self.c, x, self.height - y - height)
        return y + height

    def code(self, x, y, width, lines, size=10):
        leading = size * 1.55
        height = len(lines) * leading + 22
        if y + height > self.height - 42:
            raise ValueError(f"Code block overflows page {self.page}")
        self.c.setFillColor(colors.HexColor("#EEF3F8"))
        self.c.roundRect(x, self.height - y - height, width, height, 8, stroke=0, fill=1)
        for i, line in enumerate(lines):
            if pdfmetrics.stringWidth(line, "Code", size) > width - 24:
                raise ValueError(f"Code line too long on page {self.page}: {line}")
            self.c.setFont("Code", size)
            self.c.setFillColor(colors.HexColor(NAVY))
            self.c.drawString(x + 12, self.height - y - 18 - i * leading, line)
        return y + height

    def card(self, x, y, width, height, title, text, color=BLUE):
        self.c.setFillColor(colors.HexColor(PAPER))
        self.c.setStrokeColor(colors.HexColor(BORDER))
        self.c.roundRect(x, self.height - y - height, width, height, 10, stroke=1, fill=1)
        self.text(x + 16, y + 28, title, 15, color, True)
        self.paragraph(x + 16, y + 43, width - 32, text, 11.5, 19)

    def table(self, x, y, widths, rows, row_h=34, size=10.5):
        for i, row in enumerate(rows):
            height = row_h[i] if isinstance(row_h, list) else row_h
            xx = x
            for j, cell in enumerate(row):
                self.c.setFillColor(
                    colors.HexColor("#E7EEF5" if i == 0 else "#F7F9FB" if i % 2 else "#FFFFFF")
                )
                self.c.setStrokeColor(colors.HexColor(BORDER))
                self.c.rect(xx, self.height - y - height, widths[j], height, stroke=1, fill=1)
                style = ParagraphStyle(
                    "cell",
                    fontName="CNBold" if i == 0 else "CN",
                    fontSize=size,
                    leading=size * 1.45,
                    textColor=colors.HexColor(NAVY),
                    wordWrap="CJK",
                )
                p = Paragraph(escape(str(cell)), style)
                _, ph = p.wrap(widths[j] - 16, 1000)
                if ph > height - 12:
                    raise ValueError(f"Table cell overflow on page {self.page}: {cell}")
                p.drawOn(self.c, xx + 8, self.height - y - 6 - ph)
                xx += widths[j]
            y += height
        if y > self.height - 42:
            raise ValueError(f"Table bottom overflow on page {self.page}")
        return y

    def diagram(self, diagram):
        scale = min((self.width - 34) / diagram.width, (self.height - 52) / diagram.height)
        self.c.saveState()
        self.c.translate((self.width - diagram.width * scale) / 2, 40)
        self.c.scale(scale, scale)
        renderPDF.draw(diagram.drawing, self.c, 0, 0)
        self.c.restoreState()

    def save(self):
        if self.page != 8:
            raise ValueError("Unexpected guide page count")
        self.c.save()


def inference_diagram(pc, rc):
    d = Diagram(
        "在线架构 / 异步 DP + 多步缓存 + 20 Hz Event",
        "训练与部署共用同一控制链 · 默认 DP 请求 5 Hz / 控制 20 Hz · 图中频率均可配置",
        height=1040,
    )
    d.group(30, 125, 1380, 280, "01  后台 DP 规划线程：冻结基础模型，推荐 GPU", BLUE, "#F0F6FC")
    d.box(
        60,
        200,
        230,
        130,
        "最新规划观测",
        ["RGB 历史 + 当前本体", "20 Hz 采集；5 Hz 请求", "单槽保存最新待处理项"],
        BLUE,
        size=16,
    )
    d.box(
        330,
        200,
        300,
        130,
        "预测式条件编码",
        ["Vision + Proprio", "预测未来触觉 → Fusion", "条件 C: [B,69,128]"],
        BLUE,
        size=17,
    )
    d.box(
        675,
        200,
        300,
        130,
        "Diffusion Transformer",
        ["10 次 DDIM / 固定噪声", "输出 16 步 × 6D", "时间网格仍为 20 Hz"],
        BLUE,
        size=17,
    )
    d.box(
        1020,
        200,
        350,
        130,
        "完成后发布整段计划",
        ["源实测 TCP 锚点 → 绝对目标", "冻结上下文 + 时间 / episode", "控制线程不等待本次规划"],
        BLUE,
        size=17,
    )
    for start, end in ((290, 330), (630, 675), (975, 1020)):
        d.arrow([(start, 265), (end, 265)], BLUE)
    d.text(
        60,
        375,
        "Stage 1 离线训练保持原 20 Hz 示范、动作序列与未来触觉监督；进入 RL 后 DP 参数冻结。",
        18,
        BLUE,
    )
    d.group(30, 460, 1380, 205, "02  动作缓存：保留有效尾部，按时间选择当前目标", ORANGE, "#FCF7F0")
    d.box(
        60,
        525,
        320,
        110,
        "带时间戳的计划缓存",
        ["通常每 4 个周期切换新计划", "迟到时沿用未过期的旧尾部"],
        ORANGE,
        size=16,
    )
    d.box(
        425,
        525,
        280,
        110,
        "时间对齐 / 计划衔接",
        ["跳过计算期间已过去的步", "切换前 2 点进行渐变"],
        ORANGE,
        size=16,
    )
    d.box(
        750,
        525,
        300,
        110,
        "重定位到当前实测 TCP",
        ["绝对目标 → 当前局部增量", "不累计过去预测位移"],
        ORANGE,
        size=16,
    )
    d.box(
        1095,
        525,
        275,
        110,
        "缓存状态",
        ["剩余计划 + mask + 上下文", "年龄 / 步号 / 请求倒计时"],
        ORANGE,
        size=15,
    )
    d.arrow([(1370, 265), (1390, 265), (1390, 510), (220, 510), (220, 525)], BLUE)
    for start, end in ((380, 425), (705, 750), (1050, 1095)):
        d.arrow([(start, 580), (end, 580)], ORANGE)
    d.group(
        30,
        735,
        1380,
        220,
        "03  20 Hz 快反馈线程 / CPU Actor",
        GREEN,
        "#F0F9F6",
    )
    d.box(
        60,
        800,
        300,
        120,
        "最新 20 Hz 观测",
        ["真实双指 shear 历史 5 帧", "本体 / 时间 / 有效性", "固定池化 16×16，保留符号"],
        GREEN,
        size=16,
    )
    d.box(
        405,
        800,
        375,
        120,
        "Event Actor：455 → 128",
        ["双指 CNN + 全历史 / 差分", "当前基础动作 + 缓存状态", "tanh-Gaussian → 当前 Δa"],
        GREEN,
        size=17,
    )
    d.box(
        825,
        800,
        265,
        120,
        "当前基础动作 + Δa",
        ["单步物理动作 [B,6]", "残差范数 ≤ 5 mm", "旋转范数 ≤ 0.05 rad"],
        GREEN,
        size=16,
    )
    d.box(
        1135,
        800,
        235,
        120,
        "执行接口",
        ["当前：Mock", "未来：连续伺服 SDK", "确认命令 / 下一观测"],
        ORANGE,
        size=15,
    )
    d.arrow([(360, 860), (405, 860)], GREEN)
    d.arrow([(780, 860), (825, 860)], GREEN)
    d.arrow([(1090, 860), (1135, 860)], ORANGE)
    d.arrow([(1230, 635), (1230, 695), (650, 695), (650, 800)], ORANGE)
    d.text(1020, 687, "冻结上下文 + 队列状态", 15, ORANGE)
    d.arrow([(900, 635), (900, 675), (960, 675), (960, 800)], BLUE)
    d.text(
        40,
        990,
        "缓存到期 / 耗尽：停止，不重复最后目标。触觉无效：零残差。本体失效：拒绝执行。",
        17,
    )
    d.text(
        40,
        1020,
        "实时性能需在采集、通信和 SAC 同时运行时验证；20 Hz 配置与 CPU 合成测试不构成真机验收。",
        16,
        MUTED,
    )
    return d


def training_diagram(pc, rc):
    d = Diagram(
        "训练架构 / 20 Hz 示范 → 异步在线残差 SAC",
        "DP 离线训练、在线 RL 与纯部署分别使用明确入口；当前 CLI 均不连接机器人。",
        height=980,
    )
    d.group(
        30,
        125,
        1380,
        270,
        "Stage 1  原 DP 离线训练：20 Hz 数据，不按规划请求频率降采样",
        BLUE,
        "#F0F6FC",
    )
    d.box(
        60,
        200,
        280,
        120,
        "示范与真实未来标签",
        ["RGB + Proprio → 模型输入", "动作间隔 50 ms / 16 步", "未来触觉仅用于监督"],
        BLUE,
        size=16,
    )
    d.box(
        385,
        200,
        310,
        120,
        "预测式条件 DP",
        ["Vision / Proprio / Predictor", "Fusion / DiT", "默认 hidden=128 / layers=4"],
        BLUE,
        size=16,
    )
    d.box(
        740,
        200,
        305,
        120,
        "联合监督损失",
        ["动作扩散：epsilon MSE", "未来触觉：Smooth L1", "固定有符号目标编码器"],
        BLUE,
        size=17,
    )
    d.box(
        1090,
        200,
        280,
        120,
        "Stage 1 Checkpoint",
        ["保存训练集归一化", "原基础权重继续兼容", "在线阶段全部冻结"],
        BLUE,
        size=16,
    )
    for start, end in ((340, 385), (695, 740), (1045, 1090)):
        d.arrow([(start, 260), (end, 260)], BLUE)
    d.text(60, 365, "离线梯度更新速度由算力决定；20 Hz 是数据的物理时间分辨率。", 18, BLUE)
    d.group(
        30,
        460,
        1380,
        405,
        "Stage 2  在线 RL：控制采集 20 Hz，Learner 默认最多约 8 次更新/秒",
        GREEN,
        "#F0F9F6",
    )
    d.box(
        60,
        530,
        300,
        115,
        "统一控制链 / Collector",
        ["异步 DP + 缓存 + Event", "最新触觉 / 实际确认命令", "下一观测 / 任务奖励"],
        GREEN,
        size=16,
    )
    d.box(
        410,
        530,
        300,
        115,
        "Replay Buffer",
        ["每控制周期保存一条经验", "实际残差 + 剩余计划状态", "终止 / 超时 / 接管 / 时间"],
        ORANGE,
        size=16,
    )
    d.box(
        760,
        530,
        300,
        115,
        "墙钟限速 SAC Learner",
        ["默认 8 Hz，可设置 5–10 Hz", "每次 batch=64；预热 128 条", "无逐动作欠账 / 不追赶突发"],
        PURPLE,
        size=15,
    )
    d.box(
        1110,
        530,
        270,
        115,
        "同卡计算仲裁",
        ["DP 与 SAC 提交任务串行", "等待中的规划优先", "不硬抢占正在执行的更新"],
        BLUE,
        size=15,
    )
    d.box(
        60,
        710,
        300,
        95,
        "纯部署：相同控制链",
        ["deploy_rl：确定性 Actor", "不构建 Critic / Replay"],
        GREEN,
        size=16,
    )
    d.box(
        410,
        710,
        300,
        95,
        "Twin Q + Target Q",
        ["独立于 Actor 的触觉编码器", "Bellman 回归 / Polyak"],
        PURPLE,
        size=16,
    )
    d.box(
        760,
        710,
        300,
        95,
        "Learner Actor",
        ["优化 alpha·log pi − min Q", "完整参数快照 → 控制侧"],
        GREEN,
        size=16,
    )
    d.box(
        1110,
        710,
        270,
        95,
        "自适应温度 alpha",
        ["初始 0.01 / 目标熵 −6", "Actor / Critic 更新无 DP 梯度"],
        PURPLE,
        size=14,
    )
    d.arrow(
        [(1370, 260), (1390, 260), (1390, 440), (45, 440), (45, 510), (210, 510), (210, 530)],
        BLUE,
        True,
    )
    d.arrow([(360, 585), (410, 585)], ORANGE)
    d.arrow([(710, 585), (760, 585)], PURPLE)
    d.arrow([(1060, 585), (1110, 585)], BLUE, True)
    d.arrow([(850, 645), (850, 675), (560, 675), (560, 710)], PURPLE)
    d.arrow([(910, 645), (910, 710)], GREEN)
    d.arrow([(990, 645), (990, 675), (1240, 675), (1240, 710)], PURPLE)
    d.arrow([(710, 758), (760, 758)], GREEN, True)
    d.arrow([(910, 805), (910, 840), (45, 840), (45, 610), (60, 610)], GREEN, True)
    d.text(
        40,
        910,
        "v2 checkpoint：新增计划状态；旧 v1 RL 需从 Stage 1 重新训练。恢复时重新 reset 和规划，不恢复旧动作队列。",
        16,
    )
    d.text(
        40,
        947,
        "启动时等待首个计划；稳态控制不等待 DP 或训练完成。真实机器人仍需显式硬件参数、SDK 对接和连续控制验收。",
        16,
        MUTED,
    )
    return d


def build_guide(path, overview, learning):
    g = Guide(path)
    g.start(
        "异步 DP + Event 快反馈 + SAC 后台学习",
        "模型架构与使用指南 · v2 · 默认控制 20 Hz / DP 请求 5 Hz / SAC 限速 8 Hz",
    )
    g.paragraph(
        36,
        112,
        768,
        "DP 离线训练保留 20 Hz 示范与动作序列。在线 RL 和纯部署采用同一条异步执行链：缓存基础计划，每 50 ms 用最新触觉修正当前动作，后台按独立频率学习。",
        15,
        25,
    )
    g.card(
        36,
        205,
        244,
        145,
        "基础动作：多步规划",
        "每次输出 16 步，通常每 4 个周期切换新计划；计算期间继续消费有效缓存。",
        BLUE,
    )
    g.card(
        298,
        205,
        244,
        145,
        "触觉反馈：逐周期",
        "Actor 默认在 CPU，读取当前本体、最新 shear 与计划状态，只修正当前动作。",
        GREEN,
    )
    g.card(
        560,
        205,
        244,
        145,
        "学习：独立限速",
        "SAC 默认最多约 8 次更新/秒，每批 64 条经验；控制不等待梯度更新。",
        PURPLE,
    )
    g.table(
        36,
        382,
        [160, 608],
        [
            ["阅读路径", "内容"],
            ["第 2–3 页", "推理数据流、两阶段训练与部署"],
            ["第 4–6 页", "环境准备、离线测试、DP 训练、恢复与部署命令"],
            ["第 7–8 页", "配置与状态定义、接口边界与验收"],
        ],
        row_h=31,
        size=11,
    )
    g.start("")
    g.diagram(overview)
    g.start("")
    g.diagram(learning)
    g.start(
        "01 / 环境准备与最小闭环", "以下命令在 Windows PowerShell 项目根目录执行；CLI 均为假设备。"
    )
    g.code(
        36,
        112,
        768,
        [
            r"Set-Location 'C:\GBU_work\placement_future_dp_mlp'",
            "uv venv --python 3.11 .venv",
            r"$py = '.\.venv\Scripts\python.exe'",
            r"uv pip install --python $py -r predictive_vt\requirements.txt",
        ],
        11,
    )
    g.paragraph(
        36,
        225,
        768,
        "已配置环境可直接设置 $py。使用 uv 创建环境需要已安装 uv；GPU 运行需要 CUDA 版 PyTorch。当前测试环境是 CPU 版，不构成 4060 Ti 实测。",
        12,
        20,
    )
    g.code(
        36,
        290,
        768,
        [
            "$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'",
            '$run = "runs/async_rl_$stamp"',
            "& $py -m predictive_vt.train_rl --smoke --steps 80 `",
            "  --runtime-config predictive_vt/configs/runtime.json --output $run",
            "& $py -m pytest predictive_vt/tests -q",
        ],
        11,
    )
    g.paragraph(
        36,
        435,
        768,
        "输出 backend=mock、robot_connected=false，生成 event_rl.pt、rl_config.json、runtime_config.json、metrics.jsonl。每次必须使用新目录。",
        12,
        20,
    )
    g.paragraph(
        36,
        500,
        768,
        "--smoke 使用随机小型 DP，只验证软件闭环，不模拟真实接触物理。在线 SAC 始终异步，--async-learner 仅作为兼容参数。",
        10.5,
        17,
        ORANGE,
    )
    g.start(
        "02 / 训练基础 DP 并启动残差 RL", "Stage 1 缓存保持 20 Hz；路径仅为示例，需替换为实际数据。"
    )
    g.code(
        36,
        112,
        768,
        [
            "& $py -m predictive_vt.train --cache datasets/placement_20hz `",
            "  --config predictive_vt/configs/default.json --stage diffusion `",
            "  --steps 10000 --device cuda --output runs/dp_stage1",
            "",
            "& $py -m predictive_vt.train_rl `",
            "  --base-checkpoint runs/dp_stage1/diffusion_010000.pt `",
            "  --rl-config predictive_vt/configs/event_rl.json `",
            "  --runtime-config predictive_vt/configs/runtime.json `",
            "  --device cuda --actor-device cpu --steps 400 --output runs/rl_from_dp",
        ],
        10.5,
    )
    g.paragraph(
        36,
        340,
        768,
        "缓存按完整 episode 划分训练/验证/测试；归一化仅用训练集统计。默认 horizon=16、tactile_steps=5，视觉/触觉/动作均为 20 Hz。未来真实触觉只作监督，不能作为推理输入。",
        12,
        20,
    )
    g.paragraph(
        36,
        420,
        768,
        "--device 指 DP 与 Learner；--actor-device 指控制侧 Actor，默认 CPU。同一张 GPU 上规划与学习串行仲裁，等待中的 DP 优先，但无法硬抢占已经开始的 SAC 更新。",
        12,
        20,
    )
    g.paragraph(
        36,
        500,
        768,
        "上面 RL 命令仍使用假设备。CPU 验证改用 --device cpu；只设置 cuda 不会自动安装 GPU 支持。",
        10.5,
        17,
        ORANGE,
    )
    g.start("03 / 恢复、静态回放与纯部署测试", "沿用前文 $run 与 $stamp；输出目录必须是新的。")
    g.code(
        36,
        112,
        768,
        [
            '& $py -m predictive_vt.train_rl --resume "$run/event_rl.pt" `',
            '  --steps 80 --output "runs/rl_continue_$stamp"',
            "",
            '& $py -m predictive_vt.train_rl --resume "$run/event_rl.pt" `',
            '  --offline-updates 20 --output "runs/rl_replay_$stamp"',
            "",
            '& $py -m predictive_vt.deploy_rl --checkpoint "$run/event_rl.pt" `',
            '  --steps 80 --device cpu --actor-device cpu --output "runs/deploy_mock_$stamp"',
        ],
        10.5,
    )
    g.paragraph(
        36,
        325,
        768,
        "恢复包含模型、优化器、温度、回放、随机数、归一化与调度配置。恢复后重新 reset 并生成计划，不恢复旧队列、旧锚点或未完成的物理动作。不同的 RL/runtime 配置不能隐式覆盖。",
        12,
        20,
    )
    g.paragraph(
        36,
        405,
        768,
        "deploy_rl 不构建 Critic/Replay，不启动 Learner，输出 training_enabled=false；控制仍复用异步 DP + 缓存 + Event。--offline-updates 不受在线频率限速，仅在静态回放上更新。",
        12,
        20,
    )
    g.paragraph(
        36,
        490,
        768,
        "v2 新增计划状态，旧 v1 RL 权重明确拒绝加载；请从原 Stage 1 DP 开始新的残差 RL。Stage 1 数据与 checkpoint 保持兼容。",
        11,
        18,
        ORANGE,
    )
    g.start(
        "04 / 参数与 Actor 输入",
        "调度配置：configs/runtime.json；模型与 SAC 参数：default.json / event_rl.json。",
    )
    g.table(
        36,
        110,
        [235, 170, 363],
        [
            ["参数", "默认", "含义"],
            ["control_hz / planner_hz", "20 / 5", "动作反馈 / 规划请求频率"],
            ["execute_steps / switch_blend_steps", "4 / 2", "正常切换间隔 / 绝对目标渐变点数"],
            ["learner_hz", "8", "独立墙钟限速，无逐动作欠账"],
            ["max_plan_age_s", "0.6 s", "旧尾部最长有效年龄，耗尽即停止"],
            ["batch_size / learning_starts", "64 / 128", "批量采样 / 可训练经验预热"],
            ["sync_every_updates", "10", "完整更新后发布 Actor 快照"],
        ],
        row_h=[32, 38, 43, 38, 38, 38, 38],
        size=10.5,
    )
    g.paragraph(
        36,
        405,
        768,
        "Actor / Critic 各有独立触觉 CNN。默认原状态 340 维，加剩余计划 16×6、mask 16、计划元数据 3，共 455 维，再融合到 128 维。Replay 保存相同状态和实际有效残差。",
        12,
        20,
    )
    g.paragraph(
        36,
        490,
        768,
        "控制频率须与 Stage 1 动作时间网格一致。单次 policy.predict_action 仍是同步诊断入口；连续执行应使用 run_control / train_online。",
        11,
        18,
        ORANGE,
    )
    g.start("05 / 真机边界与验收", "当前仅完成离线软件验证，硬件参数仍是显式配置。")
    g.card(
        36,
        112,
        370,
        155,
        "硬件接口",
        "RobotBackend 实现 reset / execute_tcp_target / observe / stop。初始规划后刷新实测观测；稳态不等待 DP。hardware_template.json 默认禁用，没有自动连接参数。",
        ORANGE,
    )
    g.card(
        426,
        112,
        378,
        155,
        "连续性与失效处理",
        "按绝对时间跳过过时动作，按当前实测锚点重定位。队列到期/耗尽停止；触觉无效零修正。本体无效拒绝执行。底层 SDK 负责连续跟踪与运动约束。",
        GREEN,
    )
    g.table(
        36,
        292,
        [230, 538],
        [
            ["监测", "使用方式"],
            ["cycle_ms / command_latency_ms", "分离传感等待；检查计算 P95/P99 与源观测到确认时延"],
            ["plan_age_s / cached_steps", "检查计划年龄与缓存余量，不能只看平均推理速度"],
            ["learner_* / policy_version", "区分实际更新吞吐量与控制侧快照版本"],
        ],
        row_h=[30, 38, 38, 38],
        size=11,
    )
    g.paragraph(
        36,
        455,
        768,
        "默认尺寸 CPU 合成测试：180 个周期，P95 约 28.8 ms，最大约 38.0 ms，0 次超过 50 ms；后台 18 次更新，DP 权重不变。未包含真实采集、shear 计算或机器人通信。",
        11.5,
        19,
    )
    g.paragraph(
        36,
        514,
        768,
        "4060 Ti、真实控制周期和任务学习收益均需另行验收。完整接口与命令见同目录使用指南.md。",
        10.5,
        17,
        MUTED,
    )
    g.save()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    register_fonts()
    pc = json.loads((args.project / "configs/default.json").read_text(encoding="utf-8"))
    rc = json.loads((args.project / "configs/event_rl.json").read_text(encoding="utf-8"))
    figures = inference_diagram(pc, rc), training_diagram(pc, rc)
    for name, diagram in zip(("01_inference_architecture", "02_training_architecture"), figures):
        renderSVG.drawToFile(diagram.drawing, str(args.output / f"{name}.svg"))
        renderPDF.drawToFile(diagram.drawing, str(args.output / f"{name}.pdf"))
        path = args.output / f"{name}.svg"
        svg = (
            path.read_text(encoding="utf-8")
            .replace("font-family: CNBold", "font-family: Microsoft YaHei; font-weight: bold")
            .replace("font-family: CN", "font-family: Microsoft YaHei")
        )
        path.write_text(svg, encoding="utf-8")
    build_guide(args.output / "模型架构与使用指南.pdf", *figures)
    guide = (args.project / "RL_GUIDE.md").read_text(encoding="utf-8").replace("architecture/", "")
    (args.output / "使用指南.md").write_text(guide, encoding="utf-8")
    sources = [
        "configs/default.json",
        "configs/event_rl.json",
        "configs/runtime.json",
        "rl/planner.py",
        "rl/runtime.py",
        "rl/policy.py",
        "rl/networks.py",
        "rl/state.py",
        "train_rl.py",
        "deploy_rl.py",
    ]
    manifest = {
        "version": "async_dp_sac_v2",
        "guide_pages": 8,
        "sources": {
            n: hashlib.sha256((args.project / n).read_bytes()).hexdigest() for n in sources
        },
    }
    (args.output / "source_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print("Generated 2 vector diagrams and an 8-page guide")


if __name__ == "__main__":
    main()
