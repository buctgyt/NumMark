"""Export all eight report figures as native, editable PowerPoint objects.

Run with the existing project presentation environment:
  PYTHONPATH=/tmp/oisst_background_deps python3 scripts/rp1/build_editable_meeting_figures_20261022.py

No raster/SVG images are embedded in the presentation. Scientific plots use
Office charts with embedded XLSX data. QA previews use the same layout/data
and the locally available Noto Sans SC font, not a PowerPoint rendering.
"""
from pathlib import Path
import csv
import hashlib
import html
import io
import json
import math
import re
import zipfile

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_AXIS_CROSSES, XL_CHART_TYPE, XL_LABEL_POSITION, XL_MARKER_STYLE, XL_TICK_LABEL_POSITION, XL_TICK_MARK
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
import pymupdf

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "reports/rp1_group_meeting_20261022"
OUT = REPORT_DIR / "editable_ppt"
OUT.mkdir(parents=True, exist_ok=True)
PPT = REPORT_DIR / "RP1_组会报告全部图表_可编辑_微软雅黑.pptx"
FONT = "Microsoft YaHei"
W, H = 1600, 900
BLUE, ORANGE, INK, MUTED = "17668D", "C85C2A", "183347", "567083"
BG, GRID, PALE, WHITE, TEAL = "F5F8FB", "D7E2E9", "FBECE4", "FFFFFF", "4B7B61"
for weight in ["Regular", "Bold"]:
    pdfmetrics.registerFont(TTFont("SC" + weight, str(ROOT / f"artifacts/ppt_background/assets/NotoSansSC-{weight}.ttf")))

SOURCES = {}
SLIDES = []
CURRENT = None


def read_json(rel):
    path = ROOT / rel
    SOURCES[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text())


def read_csv(rel):
    path = ROOT / rel
    SOURCES[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open() as f:
        return list(csv.DictReader(f))


def add(kind, **kw):
    CURRENT["items"].append(dict(kind=kind, **kw))


def rect(x, y, w, h, fill=WHITE, stroke=None, radius=0, lw=1):
    add("rect", x=x, y=y, w=w, h=h, fill=fill, stroke=stroke, radius=radius, lw=lw)


def text(s, x, y, w, size=24, color=INK, bold=False, align="left", h=None):
    add("text", s=s, x=x, y=y, w=w, h=h or size * 1.45, size=size, color=color, bold=bold, align=align)


def line(x1, y1, x2, y2, color=GRID, lw=2, dash=False):
    add("line", x1=x1, y1=y1, x2=x2, y2=y2, color=color, lw=lw, dash=dash)


def arrow(x1, y1, x2, y2, color=MUTED, lw=2):
    line(x1, y1, x2, y2, color, lw)
    angle = math.atan2(y2-y1, x2-x1)
    for off in [-.5, .5]:
        line(x2, y2, x2-12*math.cos(angle+off), y2-12*math.sin(angle+off), color, lw)


def box(x, y, w, h, title, body, col=BLUE, title_size=28, body_size=23):
    rect(x, y, w, h, WHITE, GRID, 12, 1.5)
    text(title, x+14, y+16, w-28, title_size, col, True, "center")
    lines = body.split("\n")
    top = y+max(57, (h - len(lines)*body_size*1.42 + 30)/2)
    for i, s in enumerate(lines):
        text(s, x+14, top+i*body_size*1.42, w-28, body_size, INK, align="center")


def start(fig_id, title, subtitle, notes):
    global CURRENT
    CURRENT = {"figure": fig_id, "title": title, "items": [], "notes": notes}
    SLIDES.append(CURRENT)
    rect(0, 0, W, H, BG)
    text(title, 65, 35, 1470, 40, INK, True)
    text(subtitle, 68, 102, 1460, 21, MUTED)
    line(65, 144, 1535, 144, GRID, 1.5)


def footer(s, secondary=None):
    text(s, 65, 808 if secondary else 841, 1470, 18, MUTED)
    if secondary:
        text(secondary, 65, 844, 1470, 17, MUTED)


def plot(x, y, w, h, categories, series, ymin, ymax, major, ylabel, xlabel="", kind="line", fmt="0.0", skip=1):
    add("chart", x=x, y=y, w=w, h=h, categories=categories, series=series,
        ymin=ymin, ymax=ymax, major=major, ylabel=ylabel, xlabel=xlabel, chart_kind=kind, fmt=fmt, skip=skip)


audit = read_json("reports/rp1_group_meeting_20261022/audit.json")
report_audit = read_json("reports/rp1_group_meeting_20261022/report_audit.json")
defs = read_json("reports/rp1_group_meeting_20261022/definition_audit.json")
repeats = read_csv("reports/rp1_group_meeting_20261022/repeat_outcomes.csv")
temps = read_csv("reports/rp1_group_meeting_20261022/mhw_temperature_comparison.csv")
timeline = read_csv("reports/rp1_paper_evidence_v18/cases/full_context_timelines.csv")
reconstruction_rows = read_csv("reports/rp1_group_meeting_20261022/reconstruction_before_after.csv")

# 1 / F0: native flowchart.
start("F0_evaluation_framework", "研究点一：面向科学用途的水印联合评价框架",
      "输入数据、任务要求和算法配置；联合评价水印功能、科学指标与下游任务",
      "报告图1。原图：F0_evaluation_framework.png。全部框、箭头与文字均为原生PPT对象。\n"
      "实际用途容差尚未确定时，只报告指定研究要求下的结果；不替使用者设定接受标准。")
box(70, 185, 680, 142, "输入数据与任务要求", "数据集 / 单位 / 时间空间坐标 / 保存精度\n指标定义 / 结果保持要求 / 允许误差", body_size=22)
box(850, 185, 680, 142, "水印算法与实验配置", "算法类型 / 检测功能 / 消息长度 / 辅助数据\n参数选择、阈值校准与测试集评价分开", body_size=22)
arrow(410, 330, 680, 381); arrow(1190, 330, 920, 381)
box(250, 386, 1100, 105, "嵌入水印 → 保持原数据精度保存 → 重新加载",
    "计算数值误差、检查输入约束；同一份水印数据进入三个评价模块", title_size=27, body_size=21)
for cx in [300, 800, 1300]: arrow(800, 494, cx, 540)
for x, title, body in [
        (70, "水印检测与消息提取", "检出率 / 误报率\n消息比特错误率（BER）\n原始数据恢复与辅助数据"),
        (570, "科学指标与状态", "连续量 / 事件日期 / 等级\n日尺度 MHW 与 DHW\n变化幅度与数量"),
        (1070, "固定模型下游任务", "固定 POD / LSTM 重建\n相同测试位置与权重\n输出变化与任务误差")]:
    box(x, 548, 460, 165, title, body, title_size=26, body_size=22)
for cx in [300, 800, 1300]: arrow(cx, 716, 800, 754)
rect(125, 760, 1350, 65, WHITE, GRID, 10)
text("评价结果：满足指定任务要求 / 不满足 / 证据不足", 145, 769, 1310, 29, ORANGE, True, "center")
text("同时报告实验条件、变化分布、容差敏感性及数据和代码", 145, 803, 1310, 18, MUTED, align="center")
footer("实际用途的允许误差尚未确定时，报告研究设定下的结果和连续变化量，并说明结论范围。")

# 2 / F1: every cell is editable.
start("F1_repeat_outcomes", "同一份数据，换30组密钥和消息，结果是否稳定？",
      "NSHGW固定配置 · 每一格对应一次重新嵌入 · 每年30次 · 两个年份分别统计",
      "报告图2。来自repeat_outcomes.csv的NSHGW全部60次结果。30次是固定年度数据上的密钥与消息重复，不是30个年度。\n"
      "水印检测、负样本测试和输入约束通过后，分别要求MHW日期、逐日等级和DHW4/8状态完全保持。\n"
      "所有方格和标记都是原生形状；独立嵌入实验总数没有增加。")
names = ["检测与输入约束通过", "海洋热浪日期标记全部保持", "海洋热浪逐日等级全部保持", "DHW ≥4 / ≥8 状态全部保持"]
keys = ["gate", "MHW", "MHW_category", "DHW48"]
for year, y0 in [(2024, 226), (2025, 514)]:
    group = sorted([r for r in repeats if int(r["year"]) == year and r["point"] == "nshgw_0"], key=lambda r: int(r["repeat"]))
    assert len(group) == 30
    text(f"{year}年输入数据", 65, y0-47, 600, 26, INK, True)
    for j, (name, key) in enumerate(zip(names, keys)):
        yy = y0+j*47
        text(name, 65, yy+5, 335, 21, align="right")
        for i, r in enumerate(group):
            ok = r[key] == "True"; xx = 425+i*31
            rect(xx, yy, 25, 32, BLUE if ok else PALE, BLUE if ok else ORANGE, 0, .8)
            if not ok: text("×", xx, yy+2, 25, 24, ORANGE, align="center")
        text(f"{sum(r[key] == 'True' for r in group)} / 30", 1370, yy+3, 150, 26, INK, True)
    for i in [0, 4, 9, 14, 19, 24, 29]: text(str(i+1), 415+i*31, y0+194, 45, 18, align="center")
text("蓝色实心：满足该行要求     橙色×：未满足     横轴：重复编号（1—30）", 350, 757, 1160, 20)
footer("保持要求：在指定测试范围内，事件日期、等级或状态与原始结果一致；任意一处变化即不满足该行。",
       "首行包含水印检测、负样本测试和输入约束。30次重复衡量固定数据上的随机嵌入稳定性。")

# 3 / F4: native causal explanation diagram.
start("F4_mechanism_analysis", "研究点二：用对照实验解释变化发生在哪一步",
      "从输入扰动到指标计算和模型输出，以对照实验检验解释",
      "报告图3。全部节点和箭头为可编辑对象。时间平移后检测失败的对照只能支持机制分析，不能作为新成功水印配置。")
for i, (title, body) in enumerate([
        ("数值修改", "幅度 / 数量\n位置 / 时间"), ("科学计算", "连续统计 / 阈值\n事件规则 / 累积窗口"),
        ("科学结果", "日期 / 等级 / 强度\n重建输出 / 任务误差"), ("用途判断", "指定要求是否满足\n影响大小与适用条件")]):
    xx = 70+i*375; box(xx, 232, 335, 173, title, body, body_size=24)
    if i < 3: arrow(xx+340, 318, xx+369, 318)
text("三类已有对照：改变一个因素，同时记录其他条件及水印检测结果", 70, 461, 1460, 29, INK, True, "center")
for i, (title, body) in enumerate([
        ("阈值恢复", "恢复跨阈值的修改\n检查事件日期是否恢复\n强度是否仍有差异"),
        ("时间位置对照", "保持扰动分布与数量\n移动扰动发生日期\n检查窗口累积与事件变化"),
        ("固定模型对照", "固定缺测位置、模型与参照\n比较水印前后的重建结果\n区分输出变化与任务误差")]):
    box(70+i*500, 547, 460, 192, title, body, ORANGE, body_size=23)
footer("保留改变与未改变的结果；机制对照单独标记。时间移动后检测失败的结果，不作为新的成功水印方法。",
       "研究对象是计算结果的改变及其条件；实际生态损害和业务接受程度需要相应的额外证据。")

# 4 / F6: threshold computation, from checked numerical constants.
start("F6_mhw_threshold_computation", "MHW当天阈值怎样算？先求历史分位数，再按日历日平滑",
      "南纬17.625°，东经146.625° · 1982—2011年气候参考期 · 1月2日",
      "报告图4。定义与数字来自definition_audit.json和mhw_threshold_steps.csv。\n"
      "目标日期前后各5天，每个日历日计算历史第90百分位数，再以前后各15天作31天循环平滑。\n"
      "1月2日实际326个样本：参考序列起于1982年1月1日，缺少1981年末4天，不补值。")
for i, (title, body) in enumerate([
        ("① 历史样本", "每年目标日前后各5天\n合并参考期各年的样本"),
        ("② 分位数", "对每个日历日分别计算\n第90百分位数q(d)"),
        ("③ 平滑", "取前后各15个日历日\n共31个q(d)的均值"),
        ("④ 事件识别", "SST严格大于当天阈值\n再检查连续天数与间隔")]):
    xx = 70+i*375; box(xx, 232, 335, 180, title, body, body_size=21)
    if i < 3: arrow(xx+340, 322, xx+369, 322)
box(115, 515, 620, 207, "1月2日的未平滑分位数",
    f"{defs['jan02_samples']}个可用历史样本\nq(1月2日) = {defs['jan02_raw_q90_C']:.6f} ℃", body_size=29)
box(865, 515, 620, 207, "1月2日最终判定阈值",
    f"12月18日—1月17日的31个q均值\n阈值 = {defs['jan02_threshold_C']:.6f} ℃", ORANGE, body_size=27)
arrow(752, 617, 846, 617)
footer("年末与年初按日历循环平滑；同一组历史阈值用于原始数据和水印数据，不用测试年度重新计算。",
       "样本通常为30×11=330个；此例参考序列起点缺少1981年末4天，实际使用326个。")

# 5 / F7: three editable Office charts. The two main charts combine area + line.
start("F7_mhw_temperature_comparison", "MHW：水印前后的海温曲线与事件识别",
      "HGW · 2023-12-28—2024-01-14 · 南纬17.625°，东经146.625° · 气候参考及主图坐标范围相同",
      "报告图5。三个图都是Office图表，右键“编辑数据”可修改内嵌工作簿。\n"
      "主图含堆积面积图的隐藏基底与事件强度、以及SST/阈值/气候均值三条线。面积仅标示完整规则识别的事件。\n"
      "数据来自mhw_temperature_comparison.csv；没有改变原始值或重新识别事件。原始事件1月3—11日9天；水印后1月2—11日10天。")
categories = [r["date"][5:] for r in temps]
for name, x, color, title in [("original", 68, BLUE, "水印前：1月3—11日，9天"), ("marked", 838, ORANGE, "水印后：1月2—11日，10天")]:
    text(title, x+20, 168, 690, 27, INK, True)
    mu = [float(r["climate_mean_C"]) for r in temps]
    sst = [float(r[name+"_SST_C"]) for r in temps]
    member = [r[name+"_member"] == "1" for r in temps]
    assert sum(member) == (9 if name == "original" else 10)
    data = [
        dict(name="事件气候均值基底（隐藏）", values=[m if yes else None for m, yes in zip(mu, member)], style="base", color=color),
        dict(name="事件温度异常填色", values=[a-m if yes else None for a, m, yes in zip(sst, mu, member)], style="area", color="E0EAF0" if name == "original" else "F8E9E2"),
        dict(name="海温SST", values=sst, style="line", color=color, marker=True),
        dict(name="MHW判定阈值", values=[float(r["MHW_threshold_C"]) for r in temps], style="line", color=TEAL, dash=True),
        dict(name="历史气候均值", values=mu, style="line", color=MUTED, dash=True)]
    plot(x, 205, 700, 355, categories, data, 28.35, 30.17, .25, "Temperature (°C)", "Time", "combo", "0.00", 4)
for i, (label, color, dash) in enumerate([("海温SST", BLUE, False), ("MHW判定阈值", TEAL, True), ("历史气候均值", MUTED, True)]):
    line(125+i*235, 573, 170+i*235, 573, color, 2, dash)
    text(label, 178+i*235, 558, 190, 18, color)
zoom = [r for r in temps if "2024-01-01" <= r["date"] <= "2024-01-03"]
text("局部放大：1月1—3日", 88, 602, 690, 23, INK, True)
zs = [dict(name="水印前", values=[float(r["original_SST_C"]) for r in zoom], style="line", color=BLUE, marker=True),
      dict(name="水印后", values=[float(r["marked_SST_C"]) for r in zoom], style="line", color=ORANGE, marker=True),
      dict(name="阈值", values=[float(r["MHW_threshold_C"]) for r in zoom], style="line", color=TEAL, dash=True)]
plot(68, 633, 700, 166, [r["date"][5:] for r in zoom], zs, 29.47, 29.76, .1, "Temperature (°C)", "Time", "line", "0.0")
j2 = next(r for r in temps if r["date"] == "2024-01-02")
text("1月2日：约0.01℃的变化越过当天阈值", 858, 602, 670, 25, INK, True)
for y, label, col, key in [(651, "水印前", BLUE, "original_SST_C"), (693, "判定阈值", TEAL, "MHW_threshold_C"), (735, "水印后", ORANGE, "marked_SST_C")]:
    text(f"{label}：{float(j2[key]):.6f} ℃", 880, y, 630, 27, col)
footer("浅色区域仅标出完整规则识别的事件及相对气候均值的强度；12月30日虽超阈值，但未持续5天。",
       "数据点为真实逐日值，连线仅帮助阅读；局部图只缩小坐标范围，未放大扰动数值。")

# 6 / F2: event calendar and numerical cards.
start("F2_mhw_event_calendar", "0.01℃的修改，让这次海洋热浪提前1天开始",
      "HGW既有案例 · 2024年 · 南纬17.625°，东经146.625° · 完整时间序列判定后的局部展示",
      "报告图6。图中的温度数值、事件日历均为可编辑对象。\n"
      "来源full_context_timelines.csv和audit.json。全数据有多处修改，不能将累计强度变化全部归因于1月2日。\n"
      "恢复189处阈值跨越后，事件日期恢复；该事件累计强度仍为11.887262℃·天，与原始11.797262℃·天不同。")
for x, title, val, body, col in [
        (70, "1月2日：原始海温", f"{float(j2['original_SST_C']):.3f} ℃", "低于当天阈值：未计入事件", BLUE),
        (580, "当天的MHW判定阈值", f"{float(j2['MHW_threshold_C']):.6f} ℃", "历史第90百分位数，经31天平滑", INK),
        (1090, "1月2日：加水印后", f"{float(j2['marked_SST_C']):.3f} ℃", "增加约0.01℃：计入这次事件", ORANGE)]:
    rect(x, 185, 440, 156, WHITE, GRID, 12)
    text(title, x+23, 204, 394, 22, MUTED)
    text(val, x+23, 248, 394, 39, col, True)
    text(body, x+23, 302, 394, 19)
jan = [r for r in timeline if r["cell"] == "598" and "2024-01-01" <= r["date"] <= "2024-01-12"]
for j, (key, label, col) in enumerate([("original", "原始数据", BLUE), ("marked", "加水印后", ORANGE), ("restore_MHW", "恢复阈值跨越位置后", BLUE)]):
    yy = 407+j*65
    text(label, 65, yy+7, 330, 23, align="right")
    for i, r in enumerate(jan):
        active = float(r[key+"_member"]) == 1
        rect(420+i*76, yy, 63, 43, col if active else WHITE, col if active else GRID, lw=1)
        if key == "marked" and i == 1: text("+1", 420+i*76, yy+5, 63, 25, WHITE, True, "center")
    text(f"{audit['selected_event'][key]['duration_days']}天", 1360, yy+2, 150, 32, col, True)
for i in range(12): text(str(i+1), 420+i*76, 609, 63, 22, align="center")
text("2024年1月日期；实心格表示该日属于这次事件", 420, 645, 930, 20, MUTED, align="center")
text("开始日期  1月3日 → 1月2日", 85, 701, 710, 28, INK, True)
text("持续时间  9天 → 10天", 850, 701, 650, 28, INK, True)
a, b = audit["selected_event"]["original"], audit["selected_event"]["marked"]
text(f"累计强度  {a['cumulative_intensity_C_days']:.3f} → {b['cumulative_intensity_C_days']:.3f} ℃·天", 85, 751, 730, 25)
text("事件类别  一级 → 一级（保持）", 850, 751, 650, 25)
footer("MHW要求连续超阈值至少5天，并按规则合并短间隔；一次单日跨阈值本身不足以构成事件。",
       "同一份水印数据含多处修改；累计强度差异不能全部归因于1月2日。恢复事件日期后，强度仍可变化。")

# 7 / F3: numerical cells + two editable threshold charts.
start("F3_dhw_rule_and_values", "DHW的突变来自计入规则：海温本身只变了0.01℃",
      "同一HGW数据 · 南纬16.625°，东经146.875° · 按NOAA CRW定义计算OISST的DHW",
      "报告图7。DHW原术语Degree Heating Week，单位℃·周。\n"
      "HS=max(SST−MMM,0)，HS≥1时计入整个HS；DHW为84天计入值总和除以7。\n"
      "两个Office图表可编辑数据。坐标是阈值附近的局部范围，不从0开始。两处差异由窗口内多处修改共同产生。")
text("规则：HotSpot = max(海温 − MMM, 0)；≥1℃才计入，计入的是整个HotSpot。", 80, 173, 1450, 26)
text("DHW = 最近84天计入值之和 ÷ 7；单位为℃·周。MMM是固定的最大月均温气候基准。", 80, 219, 1450, 22, MUTED)
dhw_at = lambda date: next(r for r in timeline if r["cell"] == "650" and r["date"] == date)
dr = dhw_at("2024-01-08")
table = [["1月8日输入", "原始数据", "加水印后"],
         ["海温（℃）", f"{float(dr['original_SST_C']):.3f}", f"{float(dr['marked_SST_C']):.3f}"],
         ["HotSpot（℃）", f"{float(dr['original_hs']):.6f}  < 1", f"{float(dr['marked_hs']):.6f}  ≥ 1"],
         ["当日计入值（℃）", "0", f"{float(dr['marked_heat']):.6f}"]]
for j, row in enumerate(table):
    for i, value in enumerate(row):
        xx, yy = 80+i*480, 274+j*48
        fill = "E5EEF4" if j == 0 else PALE if (j, i) == (3, 2) else WHITE
        rect(xx, yy, 480, 48, fill, GRID, lw=1)
        text(value, xx+12, yy+9, 456, 23, ORANGE if (j, i) == (3, 2) else INK, j == 0 or (j, i) == (3, 2), "center")
for date, level, x, lo, hi in [("2024-02-05", 4, 90, 3.75, 4.34), ("2024-02-25", 8, 855, 7.65, 8.25)]:
    rr = dhw_at(date)
    text(f"{int(date[5:7])}月{int(date[-2:])}日：跨过{level}℃·周", x+20, 495, 650, 26, INK, True)
    vals = [float(rr[k+"_dhw"]) for k in ["original", "marked"]]
    plot(x, 535, 650, 253, ["原始数据", "加水印后"],
         [dict(name="DHW", values=vals, color=GRID, point_colors=[BLUE, ORANGE], style="line", marker=True, labels=True),
          dict(name="状态阈值", values=[level, level], color=MUTED, style="line", dash=True)],
         lo, hi, .1, "DHW（℃·周）", fmt="0.0")
footer("下方为阈值附近的局部纵轴；两个日期的差值由各自84天窗口内多处修改共同产生，不能全归因于1月8日。",
       "这是计算指标与阈值状态的变化；不代表海水多升温约1℃，也不直接证明实际生态损害。")

# 8 / F5: paired reconstruction under ONE fixed mask; native data charts.
start("F5_fixed_reconstruction", "海温重建：加水印前后，重建精度改变了多少？",
      "GAHSW · 2022年全部52周 · 同一固定POD · 同时隐藏Niño3.4区域的500个格点",
      "报告图8。沿用gahsw_0 r000既有水印数据与block_nino34缺测掩码。两幅都是可编辑的Office折线图。\n"
      "上图是同一500格点的面积加权区域均值；黑线为未加水印产品参照，蓝线/橙色虚线为加水印前/后的重建。\n"
      "右侧RMSE在500格点×52周的全部隐藏值上先平均平方误差、再开方；不是区域均值误差或逐周RMSE的平均。\n"
      "下图是逐周RMSE差值，单位10^-5℃，正值为误差增加、负值为减少；曲线未平移。\n"
      "Beckers等(2006)第3节p.185以人工隐藏已知值和RMS误差进行交叉验证。本图借用其评价思路，"
      "固定模型后测试水印影响；不是完整DINEOF复现，也不是论文已经报告的水印实验。\n"
      "https://os.copernicus.org/articles/2/183/2006/os-2-183-2006.pdf#page=3\n"
      "算法思路：Everson & Sirovich (1995)，由部分观测最小二乘估计固定基的系数。\n"
      "https://empslocal.ex.ac.uk/people/staff/reverson/archive/pubs/gappy-abs.html\n"
      "64位消息、BER=0、20个负样本中0接受、输入约束通过。本例影响很小，不推定所有科学用途可用。")
pod = report_audit["pod_case"]
met = pod["metrics"]
cats = [r["date"][5:] for r in reconstruction_rows]
vals = lambda key: [float(r[key]) for r in reconstruction_rows]
text("① 区域平均海温：原始参照与两份重建结果", 100, 169, 900, 27, INK, True)
for x, col, title, dash in [(170, INK, "原始海温参照", False), (440, BLUE, "加水印前重建", False), (710, ORANGE, "加水印后重建", True)]:
    line(x, 224, x+37, 224, col, 3, dash)
    text(title, x+47, 207, 220, 20, col)
plot(80, 247, 930, 270, cats,
     [dict(name="原始海温参照", values=vals("reference_mean_C"), color=INK, style="line"),
      dict(name="加水印前重建", values=vals("before_mean_C"), color=BLUE, style="line"),
      dict(name="加水印后重建", values=vals("after_mean_C"), color=ORANGE, style="line", dash=True)],
     25, 27.5, .5, "Temperature（℃）", skip=8)
text("蓝、橙两条重建曲线几乎重合", 190, 497, 650, 19, MUTED)
text("② 逐周RMSE变化：加水印后 − 加水印前", 100, 535, 900, 27, INK, True)
plot(80, 590, 930, 185, cats,
     [dict(name="RMSE变化", values=[v*1e5 for v in vals("RMSE_change_C")], color=ORANGE, style="line"),
      dict(name="无变化", values=[0]*len(cats), color=MUTED, style="line", dash=True)],
     -1, 2, 1, "ΔRMSE（10^-5 ℃）", xlabel="Time（2022）", fmt="0", skip=8)
rect(1040, 169, 485, 591, WHITE, GRID, 12, 1.5)
text("相同位置 · 相同模型 · 相同参照", 1060, 196, 445, 23, BLUE, True, "center")
text("500个隐藏格点 × 52周", 1060, 238, 445, 23, MUTED, align="center")
text("26,000个温度值全部参与评分", 1060, 276, 445, 21, MUTED, align="center")
line(1065, 322, 1500, 322, GRID, 1.5)
text("全年全部隐藏值的 RMSE", 1060, 344, 445, 28, INK, True, "center")
for y, label, key, col in [(400, "加水印前", "original_RMSE_C", BLUE), (507, "加水印后", "candidate_RMSE_C", ORANGE)]:
    text(label, 1060, y, 445, 22, col, align="center")
    text(f"{met[key]:.6f} ℃", 1060, y+36, 445, 39, col, True, "center")
text(f"变化：+{met['task_RMSE_change_C']:.9f} ℃", 1060, 625, 445, 24, ORANGE, True, "center")
text("两份重建输出之间的 RMS", 1060, 681, 445, 20, MUTED, align="center")
text(f"{met['output_RMS_C']:.9f} ℃", 1060, 714, 445, 23, MUTED, align="center")
text("本例：水印通过检测与输入约束；原有重建误差约0.45℃，加水印后的RMSE增量约0.00000177℃。", 65, 794, 1470, 19, INK)
text("评价思路：Beckers等（2006）§3，隐藏已知值后计算重建误差；本项目使用固定POD，不是完整DINEOF复现。", 65, 832, 1470, 17, MUTED)
text("上图为区域均值；RMSE对全部隐藏值计算。参照为原始OISST产品；单例影响很小不等于证明所有用途可用。", 65, 864, 1470, 17, MUTED)


def rgb(value):
    return RGBColor.from_string(value)


def set_font(font, size, color=INK, bold=False):
    font.name = FONT; font.size = Pt(size*.72); font.bold = bold; font.color.rgb = rgb(color)


def style_text_frame(tf, size=20, color=INK, bold=False):
    for p in tf.paragraphs:
        set_font(p.font, size, color, bold)
        for run in p.runs:
            set_font(run.font, size, color, bold)
            pr = run._r.get_or_add_rPr(); pr.set("lang", "zh-CN")
            for tag in ["a:ea", "a:cs"]:
                node = pr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}" + tag[2:])
                if node is None: node = OxmlElement(tag); pr.append(node)
                node.set("typeface", FONT)


def chart_native(slide, ob):
    cd = CategoryChartData(); cd.categories = ob["categories"]
    for s in ob["series"]: cd.add_series(s["name"], s["values"], number_format="0.000000000000000")
    typ = {"line": XL_CHART_TYPE.LINE_MARKERS, "bar": XL_CHART_TYPE.COLUMN_CLUSTERED, "combo": XL_CHART_TYPE.AREA_STACKED}[ob["chart_kind"]]
    chart = slide.shapes.add_chart(typ, *(Inches(ob[k]/100) for k in ["x", "y", "w", "h"]), cd).chart
    chart.has_legend = False; chart.has_title = False
    if ob["chart_kind"] == "combo":
        area = chart.plots[0]._element; pa = area.getparent()
        lc = OxmlElement("c:lineChart")
        group = OxmlElement("c:grouping"); group.set("val", "standard"); lc.append(group)
        vary = OxmlElement("c:varyColors"); vary.set("val", "0"); lc.append(vary)
        for ser in list(area.findall("{http://schemas.openxmlformats.org/drawingml/2006/chart}ser"))[2:]:
            area.remove(ser); lc.append(ser)
        marker = OxmlElement("c:marker"); marker.set("val", "1"); lc.append(marker)
        smooth = OxmlElement("c:smooth"); smooth.set("val", "0"); lc.append(smooth)
        for axid in area.findall("{http://schemas.openxmlformats.org/drawingml/2006/chart}axId"):
            clone = OxmlElement("c:axId"); clone.set("val", axid.get("val")); lc.append(clone)
        pa.insert(list(pa).index(area)+1, lc)
    for s, spec in zip(chart.series, ob["series"]):
        if spec["style"] == "base":
            s.format.fill.background(); s.format.line.fill.background()
        elif spec["style"] == "area":
            s.format.fill.solid(); s.format.fill.fore_color.rgb = rgb(spec["color"]); s.format.line.fill.background()
        elif spec["style"] == "bar":
            s.format.fill.solid(); s.format.fill.fore_color.rgb = rgb(spec["color"]); s.format.line.fill.background()
        else:
            s.format.line.color.rgb = rgb(spec["color"]); s.format.line.width = Pt(1.8)
            if spec.get("dash"): s.format.line.dash_style = MSO_LINE_DASH_STYLE.DASH
            s.smooth = False
            s.marker.style = XL_MARKER_STYLE.CIRCLE if spec.get("marker") else XL_MARKER_STYLE.NONE
            if spec.get("marker"):
                s.marker.size = 5; s.marker.format.fill.solid(); s.marker.format.fill.fore_color.rgb = rgb(spec["color"])
                s.marker.format.line.color.rgb = rgb(spec["color"])
        if spec.get("point_colors"):
            for point, col in zip(s.points, spec["point_colors"]):
                point.format.fill.solid(); point.format.fill.fore_color.rgb = rgb(col)
                point.format.line.color.rgb = rgb(col)
                if spec.get("marker"):
                    point.marker.style = XL_MARKER_STYLE.CIRCLE; point.marker.size = 8
                    point.marker.format.fill.solid(); point.marker.format.fill.fore_color.rgb = rgb(col)
                    point.marker.format.line.color.rgb = rgb(col)
        if spec.get("labels"):
            # Per-series data labels avoid labeling the threshold line or area series.
            labels = OxmlElement("c:dLbls")
            num = OxmlElement("c:numFmt"); num.set("formatCode", "0.000"); num.set("sourceLinked", "0"); labels.append(num)
            pos = OxmlElement("c:dLblPos"); pos.set("val", "outEnd" if spec["style"] == "bar" else "t"); labels.append(pos)
            for tag, value in [("showLegendKey", "0"), ("showVal", "1"), ("showCatName", "0"), ("showSerName", "0")]:
                node = OxmlElement("c:"+tag); node.set("val", value); labels.append(node)
            # Insertion follows the chart-series schema before cat/val or errBars.
            el = s._element; targets = [ch for ch in el if etree.QName(ch).localname in ["cat", "val", "errBars"]]
            el.insert(list(el).index(targets[0]) if targets else len(el), labels)
            # dLbls supports DrawingML text properties.
            tx = OxmlElement("c:txPr"); body = OxmlElement("a:bodyPr"); tx.append(body); tx.append(OxmlElement("a:lstStyle"))
            p = OxmlElement("a:p"); pp = OxmlElement("a:pPr"); rp = OxmlElement("a:defRPr"); rp.set("sz", "1800"); rp.set("b", "1")
            latin = OxmlElement("a:latin"); latin.set("typeface", FONT); rp.append(latin)
            ea = OxmlElement("a:ea"); ea.set("typeface", FONT); rp.append(ea)
            pp.append(rp); p.append(pp); tx.append(p)
            labels.insert(1, tx)
    va, ca = chart.value_axis, chart.category_axis
    va.minimum_scale = ob["ymin"]; va.maximum_scale = ob["ymax"]; va.major_unit = ob["major"]
    if ob["ymin"] < 0:
        va.crosses = XL_AXIS_CROSSES.MINIMUM
        ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    va.tick_labels.number_format = ob["fmt"]; va.tick_labels.number_format_is_linked = False
    for ax in [va, ca]:
        set_font(ax.tick_labels.font, 16, INK)
        ax.major_tick_mark = XL_TICK_MARK.NONE; ax.minor_tick_mark = XL_TICK_MARK.NONE
        ax.format.line.color.rgb = rgb(MUTED); ax.format.line.width = Pt(.7)
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb(GRID); va.major_gridlines.format.line.width = Pt(.5)
    for ax, title in [(va, ob["ylabel"]), (ca, ob["xlabel"])]:
        ax.has_title = bool(title)
        if title:
            ax.axis_title.text_frame.text = title; style_text_frame(ax.axis_title.text_frame, 17)
    for tag in ["tickLblSkip", "tickMarkSkip"]:
        node = ca._element.find("{http://schemas.openxmlformats.org/drawingml/2006/chart}"+tag)
        if node is None: node = OxmlElement("c:"+tag); ca._element.append(node)
        node.set("val", str(ob["skip"]))
    if ob["chart_kind"] == "bar": chart.plots[0].gap_width = 95
    # Keep blanks in event-fill series as gaps.
    disp = chart._chartSpace.find(".//{http://schemas.openxmlformats.org/drawingml/2006/chart}dispBlanksAs")
    if disp is not None: disp.set("val", "gap")
    return chart


def draw_primitive(c, ob):
    """Same-layout PDF QA; deliberately not advertised as Office rendering."""
    k = ob["kind"]
    if k == "rect":
        c.setFillColor(HexColor("#"+ob["fill"])); c.setStrokeColor(HexColor("#"+(ob.get("stroke") or ob["fill"])))
        c.setLineWidth(ob["lw"])
        c.roundRect(ob["x"], H-ob["y"]-ob["h"], ob["w"], ob["h"], ob.get("radius", 0), fill=1, stroke=bool(ob.get("stroke")))
    elif k == "line":
        c.setStrokeColor(HexColor("#"+ob["color"])); c.setLineWidth(ob["lw"]); c.setDash([6, 5] if ob.get("dash") else [])
        c.line(ob["x1"], H-ob["y1"], ob["x2"], H-ob["y2"]); c.setDash([])
    elif k == "text":
        f = "SCBold" if ob["bold"] else "SCRegular"; c.setFont(f, ob["size"]); c.setFillColor(HexColor("#"+ob["color"]))
        tw = pdfmetrics.stringWidth(ob["s"], f, ob["size"])
        xx = ob["x"] + {"left": 0, "center": (ob["w"]-tw)/2, "right": ob["w"]-tw}[ob["align"]]
        c.drawString(xx, H-ob["y"]-ob["size"]*.95, ob["s"])


def qa_chart(c, ob):
    # Preview equivalent plot geometry, with the actual chart data retained in PPTX.
    x, y, w, h = (ob[k] for k in ["x", "y", "w", "h"])
    left, top, width, height = x+85, y+12, w-105, h-65
    c.setFillColor(HexColor("#FFFFFF")); c.rect(left, H-top-height, width, height, fill=1, stroke=0)
    n = len(ob["categories"])
    xp = lambda i: left + width*((i+.5)/n if ob["chart_kind"] == "bar" else i/max(1, n-1))
    yp = lambda v: H-top-height + (v-ob["ymin"])/(ob["ymax"]-ob["ymin"])*height
    tick = math.ceil(ob["ymin"]/ob["major"]-1e-10)*ob["major"]
    decimals = len(ob["fmt"].partition(".")[2])
    while tick <= ob["ymax"]+1e-10:
        py = yp(tick)
        c.setStrokeColor(HexColor("#"+GRID)); c.setLineWidth(.8); c.line(left, py, left+width, py)
        c.setFillColor(HexColor("#"+INK)); c.setFont("SCRegular", 16); c.drawRightString(left-10, py-5, f"{tick:.{decimals}f}")
        tick += ob["major"]
    if ob["chart_kind"] == "combo":
        base, area = ob["series"][:2]; indices = [i for i, v in enumerate(base["values"]) if v is not None]
        p = c.beginPath(); p.moveTo(xp(indices[0]), yp(base["values"][indices[0]]))
        for i in indices: p.lineTo(xp(i), yp(base["values"][i]+area["values"][i]))
        for i in indices[::-1]: p.lineTo(xp(i), yp(base["values"][i]))
        p.close(); c.setFillColor(HexColor("#"+area["color"])); c.drawPath(p, fill=1, stroke=0)
    for s in ob["series"]:
        if s["style"] in ["area", "base"]: continue
        c.setStrokeColor(HexColor("#"+s["color"])); c.setLineWidth(2.3); c.setDash([7, 5] if s.get("dash") else [])
        if s["style"] == "bar":
            bw = width/n*.46
            for i, val in enumerate(s["values"]):
                col = s.get("point_colors", [s["color"]]*n)[i]; c.setFillColor(HexColor("#"+col))
                c.rect(xp(i)-bw/2, yp(0), bw, yp(val)-yp(0), stroke=0, fill=1)
        else:
            for i in range(n-1):
                if s["values"][i] is not None and s["values"][i+1] is not None:
                    c.line(xp(i), yp(s["values"][i]), xp(i+1), yp(s["values"][i+1]))
        c.setDash([])
        for i, val in enumerate(s["values"]):
            if val is None: continue
            col = s.get("point_colors", [s["color"]]*n)[i]
            if s.get("marker"):
                c.setFillColor(HexColor("#"+col)); c.circle(xp(i), yp(val), 5 if s.get("labels") else 3, stroke=0, fill=1)
            if s.get("labels"):
                c.setFillColor(HexColor("#"+col)); c.setFont("SCBold", 26)
                c.drawCentredString(xp(i), yp(val)+13, f"{val:.3f}")
    c.setStrokeColor(HexColor("#"+MUTED)); c.setLineWidth(1); c.line(left, H-top, left, H-top-height); c.line(left, H-top-height, left+width, H-top-height)
    c.setFont("SCRegular", 16); c.setFillColor(HexColor("#"+INK))
    for i, cat in enumerate(ob["categories"]):
        if i % ob["skip"] == 0: c.drawCentredString(xp(i), H-top-height-25, cat)
    if ob["xlabel"]: c.drawCentredString(left+width/2, H-top-height-50, ob["xlabel"])
    c.saveState(); c.translate(x+22, H-top-height/2); c.rotate(90); c.setFont("SCRegular", 17); c.drawCentredString(0, 0, ob["ylabel"]); c.restoreState()


def build():
    report = REPORT_DIR / "RP1_组会汇报报告_20261022.md"
    order = re.findall(r"^!\[[^\]]*\]\(([^)]+)\)", report.read_text(), re.M)
    assert [s["figure"]+".png" for s in SLIDES] == order
    prs = Presentation(); prs.slide_width = Inches(16); prs.slide_height = Inches(9)
    prs.core_properties.title = "RP1组会报告全部图表（可编辑）"
    prs.core_properties.subject = "8幅报告图：原生PPT图形与内嵌数据图表，微软雅黑"
    prs.core_properties.author = ""
    c = canvas.Canvas(str(OUT / "QA_替代字体版式预览.pdf"), pagesize=(W, H))
    issues = []; charts = []; counts = []
    for sn, sl in enumerate(SLIDES, 1):
        ps = prs.slides.add_slide(prs.slide_layouts[6]); ps.name = f"图{sn} {sl['title']}"
        for oi, ob in enumerate(sl["items"]):
            kind = ob["kind"]
            if kind != "line":
                x, y, w, h = [ob[a] for a in ["x", "y", "w", "h"]]
                if x < 0 or y < 0 or x+w > W+.1 or y+h > H+.1: issues.append(f"Slide {sn} bounds: {kind} {ob}")
            if kind == "rect":
                typ = MSO_SHAPE.ROUNDED_RECTANGLE if ob["radius"] else MSO_SHAPE.RECTANGLE
                sh = ps.shapes.add_shape(typ, *(Inches(ob[k]/100) for k in ["x", "y", "w", "h"]))
                if ob["radius"]: sh.adjustments[0] = min(.18, ob["radius"]/min(w, h))
                sh.fill.solid(); sh.fill.fore_color.rgb = rgb(ob["fill"])
                if ob["stroke"]: sh.line.color.rgb = rgb(ob["stroke"]); sh.line.width = Pt(ob["lw"]*.72)
                else: sh.line.fill.background()
            elif kind == "line":
                sh = ps.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, *(Inches(ob[k]/100) for k in ["x1", "y1", "x2", "y2"]))
                sh.line.color.rgb = rgb(ob["color"]); sh.line.width = Pt(ob["lw"]*.72)
                if ob["dash"]: sh.line.dash_style = MSO_LINE_DASH_STYLE.DASH
            elif kind == "text":
                font_name = "SCBold" if ob["bold"] else "SCRegular"
                tw = pdfmetrics.stringWidth(ob["s"], font_name, ob["size"])
                if tw > w+1: issues.append(f"Slide {sn} text width {tw:.1f}>{w}: {ob['s']}")
                sh = ps.shapes.add_textbox(*(Inches(ob[k]/100) for k in ["x", "y", "w", "h"]))
                tf = sh.text_frame; tf.clear(); tf.word_wrap = False; tf.auto_size = MSO_AUTO_SIZE.NONE
                tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0; tf.vertical_anchor = MSO_ANCHOR.TOP
                p = tf.paragraphs[0]; p.space_before = p.space_after = Pt(0); p.line_spacing = 1.0
                p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[ob["align"]]
                p.add_run().text = ob["s"]; style_text_frame(tf, ob["size"], ob["color"], ob["bold"])
            else:
                chart = chart_native(ps, ob); sh = ps.shapes[-1]
                charts.append({"slide": sn, "shape_id": sh.shape_id, "spec": ob})
            sh.name = f"图{sn}_{oi+1:03d}_{kind}" + ("_"+ob["s"][:30] if kind == "text" else "")
            if kind == "chart": qa_chart(c, ob)
            else: draw_primitive(c, ob)
        ps.notes_slide.notes_text_frame.text = sl["notes"] + "\n字体：Microsoft YaHei（微软雅黑）；未嵌入字体文件。\n图表数据及来源保存在同目录editable_ppt文件夹。"
        style_text_frame(ps.notes_slide.notes_text_frame, 18)
        counts.append({"slide": sn, "figure": sl["figure"], "shapes": len(ps.shapes), "charts": sum(s.has_chart for s in ps.shapes)})
        c.showPage()
    c.save(); prs.save(PPT)
    # Set theme/master/layout, Chinese/Latin and chart font declarations uniformly.
    with zipfile.ZipFile(PPT) as z: entries = {n: z.read(n) for n in z.namelist()}
    for n, b in list(entries.items()):
        if n.startswith("ppt/") and n.endswith(".xml"):
            tree = etree.fromstring(b)
            for e in tree.iter():
                if "typeface" in e.attrib: e.set("typeface", FONT)
            entries[n] = etree.tostring(tree, xml_declaration=True, encoding="UTF-8", standalone=True)
        elif n.startswith("ppt/embeddings/") and n.endswith(".xlsx"):
            with zipfile.ZipFile(io.BytesIO(b)) as wb:
                wb_entries = {name: wb.read(name) for name in wb.namelist()}
            styles = etree.fromstring(wb_entries["xl/styles.xml"])
            for e in styles.findall(".//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}font/{http://schemas.openxmlformats.org/spreadsheetml/2006/main}name"):
                e.set("val", FONT)
            wb_entries["xl/styles.xml"] = etree.tostring(styles, xml_declaration=True, encoding="UTF-8", standalone=True)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as wb:
                for name, data in wb_entries.items(): wb.writestr(name, data)
            entries[n] = buf.getvalue()
    with zipfile.ZipFile(PPT, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in entries.items(): z.writestr(name, data)
    # Reopen and compare every native chart value with the intended data.
    reopened = Presentation(PPT)
    for item in charts:
        shape = next(s for s in reopened.slides[item["slide"]-1].shapes if s.shape_id == item["shape_id"])
        assert len(shape.chart.series) == len(item["spec"]["series"])
        assert [str(x.label) for x in shape.chart.plots[0].categories] == item["spec"]["categories"]
        if item["spec"]["ymin"] < 0:
            assert shape.chart.value_axis.crosses == XL_AXIS_CROSSES.MINIMUM
            assert shape.chart.category_axis.tick_label_position == XL_TICK_LABEL_POSITION.LOW
        for actual, expected in zip(shape.chart.series, item["spec"]["series"]):
            assert actual.name == expected["name"]
            for a, b in zip(actual.values, expected["values"]):
                assert (a is None and b is None) or (a is not None and b is not None and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)), (a, b)
    fonts = set(); workbook_fonts = set(); picture_count = 0; workbooks = []
    with zipfile.ZipFile(PPT) as z:
        assert z.testzip() is None
        assert not any(n.startswith("ppt/media/") for n in z.namelist()), "No figure may be flattened into an image"
        for n in z.namelist():
            if n.endswith(".xml"):
                tree = etree.fromstring(z.read(n))
                fonts.update(e.get("typeface") for e in tree.iter() if "typeface" in e.attrib)
                picture_count += len(tree.findall(".//{http://schemas.openxmlformats.org/presentationml/2006/main}pic"))
                # OOXML data-label child order matters to Office, even when parsers accept it.
                label_order = ["dLbl", "numFmt", "spPr", "txPr", "dLblPos", "showLegendKey", "showVal", "showCatName", "showSerName", "showPercent", "showBubbleSize", "separator", "showLeaderLines", "leaderLines", "extLst"]
                for node in tree.findall(".//{http://schemas.openxmlformats.org/drawingml/2006/chart}dLbls"):
                    ix = [label_order.index(etree.QName(ch).localname) for ch in node]
                    assert ix == sorted(ix), (n, ix)
            if n.startswith("ppt/embeddings/") and n.endswith(".xlsx"):
                with zipfile.ZipFile(io.BytesIO(z.read(n))) as wb:
                    assert wb.testzip() is None
                    st = etree.fromstring(wb.read("xl/styles.xml"))
                    workbook_fonts.update(e.get("val") for e in st.findall(".//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}font/{http://schemas.openxmlformats.org/spreadsheetml/2006/main}name"))
                workbooks.append(n)
    assert fonts == {FONT}, fonts
    assert workbook_fonts == {FONT}, workbook_fonts
    assert picture_count == 0 and len(workbooks) == len(charts) == 7
    assert len(reopened.slides) == len(order) == 8
    for sl in reopened.slides: assert sl.notes_slide.notes_text_frame.text
    SOURCES[str(report.relative_to(ROOT))] = hashlib.sha256(report.read_bytes()).hexdigest()
    SOURCES[str(Path(__file__).relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUT / "layout.json").write_text(json.dumps(SLIDES, ensure_ascii=False, indent=2))
    (OUT / "chart_data.json").write_text(json.dumps(charts, ensure_ascii=False, indent=2))
    validation = {"slides": 8, "report_figure_order_matched": True, "slide_objects": counts, "native_charts": len(charts),
                  "embedded_editable_workbooks": len(workbooks), "chart_values_reopened_and_checked": True,
                  "chart_categories_reopened_and_checked": True, "negative_axis_labels_at_bottom_checked": True,
                  "raster_or_svg_pictures": picture_count, "font_declarations": sorted(fonts), "workbook_font_declarations": sorted(workbook_fonts),
                  "chart_data_label_xml_order_checked": True, "font_embedded": False,
                  "preview": "Same-layout/data QA using Noto Sans SC; not rendered by PowerPoint; Microsoft YaHei unavailable locally",
                  "layout_issues": issues, "source_sha256": SOURCES, "pptx_sha256": hashlib.sha256(PPT.read_bytes()).hexdigest()}
    (OUT / "validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2))
    doc = pymupdf.open(OUT / "QA_替代字体版式预览.pdf")
    contact = Image.new("RGB", (1640, 1880), "#DCE5ED")
    for i, page in enumerate(doc):
        png = OUT / f"QA_{i+1:02d}.png"; page.get_pixmap(matrix=pymupdf.Matrix(1, 1)).save(png)
        thumb = Image.open(png).convert("RGB"); thumb.thumbnail((800, 450)); contact.paste(thumb, (10+(i%2)*820, 10+(i//2)*470))
    contact.save(OUT / "QA_替代字体总览.png")
    (OUT / "README.md").write_text("# 报告图表的可编辑PPT\n\n"
        "主文件：[RP1_组会报告全部图表_可编辑_微软雅黑.pptx](../RP1_组会报告全部图表_可编辑_微软雅黑.pptx)。\n\n"
        "按正文图1至图8排列，一图一页，16:9。流程框、箭头、方格、说明和数值文字均为PowerPoint原生对象；"
        "温度曲线、DHW对比和POD重建对比共7个原生图表，每个图表含独立Excel工作簿，可右键选择“编辑数据”。"
        "MHW主图是面积图与折线图的组合，隐藏的气候均值基底用于把事件填色抬高到正确温度。\n\n"
        "图8已替换为同一缺测掩码下的水印前后重建对比：区域平均海温三条曲线、逐周RMSE变化及全年任务误差。"
        "使用原有GAHSW实例的全部52周、500个隐藏格点；文献依据与评价范围写入演讲者备注。\n\n"
        "全部显式及主题字体统一为Microsoft YaHei（微软雅黑），含中文、英文、图表和演讲者备注。未嵌入字体文件，"
        "请在已安装微软雅黑的PowerPoint环境打开。此目录QA预览使用Noto Sans SC检查版式，并非PowerPoint实际渲染或微软雅黑预览。\n\n"
        "[validation.json](validation.json)记录页数、字体、零图片对象、7个内嵌工作簿及数值核对；"
        "[chart_data.json](chart_data.json)保存图表原始数据；[layout.json](layout.json)保存完整对象布局。\n\n"
        "生成命令：`PYTHONPATH=/tmp/oisst_background_deps python3 scripts/rp1/build_editable_meeting_figures_20261022.py`。\n")
    print(json.dumps({"pptx": str(PPT), "slides": 8, "native_charts": len(charts), "font": FONT, "layout_issues": issues}, ensure_ascii=False))
    if issues: raise SystemExit("Layout issues require correction")


if __name__ == "__main__":
    build()
