"""Complete research meeting presentation, from the checked report and figure data.

Run: TMPDIR=... PYTHONPATH=/tmp/oisst_background_deps python3 <this file>
Titles are exactly 32 pt and body/table text exactly 22 pt on every slide.
Native PowerPoint objects and embedded-workbook charts remain editable.
"""
from pathlib import Path
import copy
import csv
import hashlib
import io
import json
import math
import re
import zipfile

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.dml.color import RGBColor
from pptx.oxml.xmlchemy import OxmlElement
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen import canvas
import pymupdf
import build_editable_meeting_figures_20261022 as figures

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "reports/rp1_group_meeting_20261022"
OUT = REPORT_DIR / "full_presentation"
OUT.mkdir(exist_ok=True)
PPT = REPORT_DIR / "RP1_完整版组会汇报_20261022_微软雅黑.pptx"
REPORT = REPORT_DIR / "RP1_组会汇报报告_20261022.md"
FONT = "Microsoft YaHei"
W, H = 1600, 900
BLUE, ORANGE, INK, MUTED = figures.BLUE, figures.ORANGE, figures.INK, figures.MUTED
BG, GRID, WHITE, TEAL = figures.BG, figures.GRID, figures.WHITE, figures.TEAL
PALE = "EAF2F7"
SIZES = dict(title=32, body=22, chart_label=14, source=11, section=11, page=11)
SLIDES = []
CURRENT = None
SOURCES = {}
FIGURE_COVERAGE = {}


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_json(p):
    p = ROOT / p
    SOURCES[str(p.relative_to(ROOT))] = digest(p)
    return json.loads(p.read_text())


def read_csv(p):
    p = ROOT / p
    SOURCES[str(p.relative_to(ROOT))] = digest(p)
    return list(csv.DictReader(p.open()))


report = REPORT.read_text()
SOURCES[str(REPORT.relative_to(ROOT))] = digest(REPORT)
audit = read_json("reports/rp1_group_meeting_20261022/audit.json")
definition = read_json("reports/rp1_group_meeting_20261022/definition_audit.json")
pod = read_json("reports/rp1_group_meeting_20261022/reconstruction_before_after_audit.json")
latest = read_json("results/rp1_remaining3_full_tasks_v23/summary.json")
repeats = read_csv("reports/rp1_group_meeting_20261022/repeat_outcomes.csv")
timelines = read_csv("reports/rp1_paper_evidence_v18/cases/full_context_timelines.csv")
chart_source = read_json("reports/rp1_group_meeting_20261022/editable_ppt/chart_data.json")
SOURCES["scripts/rp1/build_editable_meeting_figures_20261022.py"] = digest(Path(figures.__file__))
chart_groups = {name: [c["spec"] for c in chart_source if c["slide"] == sn] for name, sn in [("MHW", 5), ("DHW", 7), ("POD", 8)]}


def add(kind, **kw):
    CURRENT["items"].append(dict(kind=kind, **kw))


def rect(x, y, w, h, fill=WHITE, stroke=None, radius=12, lw=1):
    add("rect", x=x, y=y, w=w, h=h, fill=fill, stroke=stroke, radius=radius, lw=lw)


def line(x1, y1, x2, y2, color=GRID, lw=1.5, dash=False):
    add("line", x1=x1, y1=y1, x2=x2, y2=y2, color=color, lw=lw, dash=dash)


def arrow(x1, y1, x2, y2, color=MUTED):
    line(x1, y1, x2, y2, color, 2)
    a = math.atan2(y2-y1, x2-x1)
    for off in (-.5, .5):
        line(x2, y2, x2-12*math.cos(a+off), y2-12*math.sin(a+off), color, 2)


def wrapped(s, width, size, bold):
    font = "SCBold" if bold else "SCRegular"
    result = []
    for paragraph in str(s).split("\n"):
        current = ""
        for c in paragraph:
            if current and pdfmetrics.stringWidth(current+c, font, size) > width-10:
                # Keep closing punctuation off the beginning of a wrapped line.
                if c in "。，；：！？、）》】" and len(current)>1:
                    result.append(current[:-1].rstrip()); current=current[-1]+c
                else:
                    result.append(current.rstrip()); current = c.lstrip()
            else:
                current += c
        result.append(current)
    return result


def text(s, x, y, w, role="body", color=INK, bold=False, align="left", max_lines=None):
    size = SIZES[role]/.72
    lines = wrapped(s, w, size, bold)
    if max_lines is not None:
        assert len(lines) <= max_lines, (len(SLIDES), s, len(lines), max_lines)
    for i, value in enumerate(lines):
        add("text", s=value, x=x, y=y+i*size*1.26, w=w, h=size*1.25,
            role=role, pt=SIZES[role], size=size, color=color, bold=bold, align=align)
    return len(lines)*size*1.26


def new(title, section, source, notes, report_section, figure=None, appendix=False):
    global CURRENT
    CURRENT = dict(title=title, section=section, items=[], notes=notes, source=source,
                   report_section=report_section, appendix=appendix)
    SLIDES.append(CURRENT)
    if figure:
        for f in figure.split(","):
            FIGURE_COVERAGE.setdefault(f, []).append(len(SLIDES))
    rect(0, 0, W, H, BG, radius=0)
    rect(65, 63, 7, 55, BLUE, radius=0)
    text(title, 92, 61, 1440, "title", bold=True, max_lines=1)
    text(section, 94, 124, 1430, "section", color=BLUE)
    line(65, 162, 1535, 162)
    line(65, 835, 1535, 835, GRID, 1)
    text(source, 65, 850, 1360, "source", color=MUTED, max_lines=1)
    text(f"{len(SLIDES):02d}", 1450, 846, 80, "page", color=MUTED, align="right")


def takeaway(s, color=BLUE, y=766):
    rect(65, y, 1470, 56, PALE if color == BLUE else "F9EEE7", radius=6)
    text(s, 85, y+8, 1430, color=color, bold=True, max_lines=1)


def bullets(items, x, y, w, gap=22):
    for item in items:
        text("•", x, y, 30, color=BLUE)
        h = text(item, x+38, y, w-38)
        y += h+gap
    return y


def card(x, y, w, h, title, body, color=BLUE):
    rect(x, y, w, h, WHITE, GRID)
    used = text(title, x+25, y+24, w-50, color=color, bold=True)
    text(body, x+25, y+used+44, w-50)


def table(headers, rows, widths, x=65, y=210, row_h=70, head_h=70, align=None, highlights=None):
    total = sum(widths)
    assert y+head_h+len(rows)*row_h <= 825, (len(SLIDES), "table height")
    for j, row in enumerate([headers]+rows):
        yy = y if j == 0 else y+head_h+(j-1)*row_h
        hh = head_h if j == 0 else row_h
        xx = x
        for k, (s, ww) in enumerate(zip(row, widths)):
            fill = "E4EDF4" if j == 0 else (WHITE if j%2 else "F0F5F8")
            if highlights and (j-1, k) in highlights:
                fill = "F9E9E1"
            rect(xx, yy, ww, hh, fill, GRID, radius=0, lw=.8)
            size = SIZES["body"]/.72
            n = len(wrapped(str(s), ww-26, size, j == 0))
            assert n*size*1.26 <= hh-5, (len(SLIDES), s, "cell too high", hh)
            text(str(s), xx+13, yy+(hh-n*size*1.26)/2, ww-26, bold=j == 0,
                 align=(align[k] if align else "left"))
            xx += ww
    return y+head_h+len(rows)*row_h


def chart(spec, x, y, w, h):
    ob = copy.deepcopy(spec)
    ob.update(kind="chart", x=x, y=y, w=w, h=h)
    CURRENT["items"].append(ob)


def legend(items, x, y, step=270):
    for i, (label, col, dash) in enumerate(items):
        xx=x+i*step
        line(xx, y+13, xx+38, y+13, col, 2, dash)
        text(label, xx+50, y, step-55, "chart_label", color=col)


# 01—26: main talk, report sections I—IX.
new("面向科学用途的数值型数据水印 Benchmark", "RP1 · 组会汇报 · 2026年10月22日",
    "依据：RP1组会汇报报告（2026-10-22）；展示既有实验，不增加独立试验计数。",
    "开场说明：本次围绕一个benchmark组织两个研究点。我们关心水印能否核验，以及带水印数据进入科学计算后结果是否保持。"
    "本次展示代表案例，不是全部实验。省略上一周调整过程，直接进入问题、证据和结论。", "导言")
text("对于某类科学数据和某项用途，", 115, 228, 1360, bold=True, color=BLUE)
text("某种水印方法在什么条件下适用，依据是什么？", 115, 283, 1360, bold=True, color=BLUE)
card(115, 394, 650, 245, "研究点一｜联合评价与Benchmark", "水印检测、科学指标、下游任务\n形成可复核的用途对比结果")
card(805, 394, 680, 245, "研究点二｜机制与适用边界", "阈值、时间累积、模型输入\n解释变化原因，保留影响较小的案例", ORANGE)
text("主要实证：海温数据上的MHW、DHW与固定POD重建", 115, 696, 1360)

new("总问题与两个研究点", "研究问题与贡献", "报告：第一节；研究点一与研究点二属于同一个benchmark。",
    "研究点一解决怎样评价、结果怎样；研究点二解释为什么变化、什么条件下成立。方法覆盖不是算法排行榜，机制案例也不能替代总体证据。", "一")
table(["研究点", "核心问题", "形成的结果"], [
    ["一：联合评价", "怎样同时评价水印功能\n与科学结果保持？", "评价协议、用途对比表\n可复算实验结果"],
    ["二：机制与边界", "哪些修改会改变结果？\n什么条件下仍能保持？", "机制解释、失败原因\n指定条件下的方法选择依据"]], [320, 570, 580], row_h=165, head_h=70)
text("两者的联系：先观察用途差异，再用针对性对照解释原因。", 95, 654, 1410)
takeaway("研究目标：评价方法对具体科学用途的适用性。")

new("研究对象与结论范围", "数据与任务", "报告：导言、第二节、第六至八节。",
    "日尺度数据是OISST v2.1，周尺度数据是OI.v2。MHW是基于完整序列的识别，不是预报；POD使用同周可见位置填补隐藏位置，不是未来预测。"
    "当前证据主要在海温，跨领域通用主张需要另外的数据和任务支撑。", "导言、二")
table(["数据", "本次重点用途", "结果对象"], [
    ["日尺度OISST v2.1", "MHW事件识别", "日期、持续时间、强度与等级"],
    ["日尺度OISST v2.1", "DHW累积状态计算", "连续DHW与4/8阈值状态"],
    ["周尺度OI.v2", "固定POD缺失值重建", "重建温度、RMSE与MAE"]], [390, 440, 640], row_h=100)
bullets(["当前证据限定于已测试的数据、方法配置与任务。", "未来预测、真实缺测场景和跨领域通用性仍需额外验证。"], 95, 634, 1410, gap=14)

new("研究点一：科学用途的联合评价框架", "评价框架", "报告：第二节；检测失败或超过误差上限的配置仍保留科学评价结果。",
    "原始数据嵌入水印后按原精度保存并重新读取，三种评价使用同一份数据。结论同时保留消息量、辅助信息、检测条件与科学变化。", "二", "F0_evaluation_framework")
card(65, 198, 690, 130, "输入数据与任务要求", "结构、单位、坐标、科学结果保持要求")
card(805, 198, 730, 130, "算法与参数配置", "密钥、消息、辅助信息、检测阈值")
arrow(410, 333, 665, 370); arrow(1160, 333, 935, 370)
rect(250, 377, 1100, 72, WHITE, GRID)
text("嵌入水印 → 按原精度保存 → 重新加载", 275, 392, 1050, bold=True, align="center")
for cx in (300,800,1300): arrow(800, 453, cx, 489)
for x, title, body in [(65,"水印功能", "检出与误报\n消息BER、原始数据恢复"),
                        (565,"科学指标", "连续量、事件与状态\n变化幅度、数量和位置"),
                        (1065,"下游任务", "固定模型与测试位置\n输出变化和任务误差")]:
    card(x, 497, 470, 195, title, body)
takeaway("输出：满足指定要求、不满足或证据不足，并给出条件和依据。")

new("判定依据：定义、研究要求与实际用途", "评价解释", "报告：第二节；baseline复现要求与科学结果保持要求是两个不同问题。",
    "没有业务容差不会阻止benchmark计算。我们可以按明确的研究条件汇报结果及容差敏感性，但不替业务人员宣布可用。"
    "事件标签改变不自动等于严重损害；严格日期保持只是一个明确且可复算的研究要求。", "二")
table(["依据", "回答的问题", "例子"], [
    ["领域定义", "指标怎样计算？", "MHW第90百分位阈值、持续天数\nDHW的HotSpot筛选与84日窗口"],
    ["研究保持要求", "本次实验要求保持什么？", "事件日期完全一致\n或连续量在指定容差内"],
    ["实际用途要求", "什么变化会影响具体使用？", "应用场景、允许误差及来源\n缺少依据时保留为未评价"]], [290, 460, 720], row_h=130)
takeaway("可以给出条件化结果；不把任意标签变化直接解释为严重损害。")

new("方法覆盖：33项方法与多种技术机制", "方法覆盖", "报告：第三节；全部33项的方法介绍见附录27—32页。",
    "按文献研究对象介绍18项数值与关系型方法、10项科学数据方法、5项生成数据方法。分类有交叉。"
    "零水印不直接修改输入，生成方法需对比无水印与有水印的生成输出。这里不做所有方法在同一分数上的简单排序。", "三")
card(65, 220, 470, 355, "18项｜数值与关系型", "AK、QIM、Sion\nHGW、NSHGW、SDHSW\nGAHSW、TabularMark等")
card(565, 220, 470, 355, "10项｜科学数据", "ST-Mark、Physics-aware\nDataset DWT、Medical CP\nDEM-DCT、TIN零水印等")
card(1065, 220, 470, 355, "5项｜生成数据", "WGTD、TabWak、MUSE\nTableMark、TimeWak\n比较生成误差与水印附加变化")
text("覆盖：低位、量化、统计编码、约束优化、可逆隐藏、变换域、神经网络等。", 85, 627, 1430)
takeaway("方法功能和数据处理方式不同；用途比较需要保留这些差异。")

new("检测、消息提取与可逆性需要分别评价", "代表方法功能", "报告：第四节；辅助文件大小为2024年记录，不包含全部运行资源。",
    "AK按密钥读取指定比特并统计匹配，它能检测水印，但当前接口没有独立64位消息输入。消息提取与无损恢复原始数据不同。"
    "NSHGW、SDHSW、HGW的无损恢复结论来自独立检查：每年30/30次一致。B1 RMS≤0.001℃、max≤0.01℃；B2 RMS≤0.01℃、max≤0.05℃。", "四")
table(["配置", "水印检测", "独立消息", "原始数据恢复", "约束", "辅助文件"], [
    ["AK", "密钥比特统计", "无独立输入", "本配置未提供", "B1", "25字节"],
    ["NSHGW", "支持", "64位", "已验证", "B1", "3,576—3,598字节"],
    ["SDHSW", "支持", "64位", "已验证", "B1", "13,228—15,127字节"],
    ["HGW", "支持", "64位", "已验证", "B2", "8,786—8,818字节"]],
    [180,250,210,260,110,460], row_h=83)
text("B1：RMS ≤ 0.001℃，最大误差 ≤ 0.01℃；B2：0.01℃与0.05℃。", 85, 651, 1430)
takeaway("能提取消息 ≠ 能恢复原始数据；可逆也不等于直接使用时指标不变。")

new("30次重复：更换密钥和消息，重新嵌入", "重复实验设计", "报告：第四节；4个代表配置 × 2个年度 × 每年30次，共240份水印数据。",
    "每个年度和配置都从原始数据出发，不在上一次的水印数据上继续叠加。密钥按不同索引派生，有消息的方法也更换64位消息。"
    "同一年度输入、配置和评价阈值保持固定。30次是嵌入随机因素的重复，不是30个独立年度。", "四")
for x, title, body in [(65,"固定条件", "原始年度数据\n算法参数与科学阈值"),
                        (565,"变化因素", "30组密钥\n消息方法同时更换消息"),
                        (1065,"每次完整执行", "重新嵌入、保存与读取\n检测、指标与任务评价")]:
    card(x, 225, 470, 255, title, body)
arrow(540, 350, 560, 350); arrow(1040, 350, 1060, 350)
bullets(["2024年和2025年分别统计，两个年度不混成同一组。", "同时保留逐次结果、变化数量及条件置信区间。", "全部33种方法并没有各自完成30次独立重复。"], 95, 538, 1410, gap=16)
takeaway("重复验证固定配置下的稳定性；跨时期与跨区域仍需单独验证。")

new("代表用途对比：检测通过后，科学结果仍不同", "重复实验结果", "报告：第四节；每格为同时满足检测、负样本与输入约束后的保持次数。",
    "四个配置都30/30通过检测及输入约束，但科学结果保持明显不同。HGW在这里的完全保持要求下为0/30，不等于每个温度值严重损坏。"
    "四种方法的信息量、辅助信息和约束组不同，此表不是统一性能排行榜。", "四")
names = {"ak_0":"AK", "nshgw_0":"NSHGW", "sdhsw_0":"SDHSW", "hgw_0":"HGW"}
rep_summary = []
for point in names:
    for year in (2024,2025):
        group = [r for r in repeats if r["point"] == point and int(r["year"]) == year]
        assert len(group) == 30
        counts = [sum(r[k] == "True" for r in group) for k in ("gate","MHW","MHW_category","DHW48")]
        rep_summary.append([names[point],str(year)]+[f"{n}/30" for n in counts])
        assert "| " + " | ".join(rep_summary[-1]) + " |" in report
table(["配置", "年度", "检测与\n输入约束", "MHW日期\n保持", "MHW逐日\n等级保持", "DHW两状态\n保持"], rep_summary,
      [220,155,280,270,275,270], y=190, row_h=55, head_h=92, align=["left"]+["center"]*5)
takeaway("保持次数必须结合变化幅度与容差理解，不能直接译为“完全不可用”。")

new("NSHGW逐次结果：用途要求影响通过次数", "重复结果可视化", "报告图2；方格对应一次重新嵌入；每年30次；灰框为未满足该项联合要求。",
    "蓝色表示满足，灰框表示未满足。在2024年，日期保持16/30而DHW状态保持29/30；2025年分别12/30、27/30。"
    "2024年日期保持的逐项95%区间约34.3%—71.7%，DHW约82.8%—99.9%，仅反映固定数据与配置下的条件不确定性。", "四", "F1_repeat_outcomes")
labels = ["检测与输入约束", "MHW日期保持", "MHW逐日等级保持", "DHW状态保持"]
for year, y0 in ((2024,198),(2025,477)):
    text(f"{year}年", 85, y0, 1450, bold=True, color=BLUE)
    group = sorted([r for r in repeats if r["point"] == "nshgw_0" and int(r["year"]) == year], key=lambda r:int(r["repeat"]))
    for j,k in enumerate(("gate","MHW","MHW_category","DHW48")):
        yy=y0+55+j*46
        text(labels[j], 85, yy, 340)
        for i,r in enumerate(group):
            passed = r[k] == "True"
            rect(440+i*29, yy+3, 24, 27, BLUE if passed else WHITE, BLUE if passed else GRID, radius=2)
        text(f"{sum(r[k]=='True' for r in group)}/30", 1350, yy, 160, color=BLUE, bold=True)
    for i in (0,9,19,29): text(str(i+1), 436+i*29, y0+243, 50, "chart_label", color=MUTED)
takeaway("部分配置满足指定用途要求；更换密钥和消息后，成功并非必然。")

new("研究点二：解释水印影响发生在哪一步", "机制分析框架", "报告：第五节；解释性对照继续记录水印检测结果。",
    "从修改幅度、位置、时间进入科学计算规则，再看科学结果与具体要求。阈值恢复验证跨阈值修改，时间对照验证窗口依赖，固定模型对照看输出与误差。"
    "时间平移后水印检测失败的结果只用于解释机制，不能推荐为新的成功配置。", "五", "F4_mechanism_analysis")
for i,(title,body) in enumerate([("数值修改","幅度、数量\n位置与时间"),("科学计算","阈值、事件规则\n累积窗口、模型"),("科学结果","日期、等级、强度\n重建输出与误差"),("用途判断","指定要求是否满足\n结论成立的条件")]):
    card(65+375*i, 217, 345, 205, title, body)
    if i<3: arrow(414+375*i, 319, 435+375*i,319)
for x,title,body in [(65,"阈值恢复","恢复跨阈值修改\n检查日期与连续指标"),(565,"时间位置对照","保持扰动规模\n改变日期或恢复完整窗口"),(1065,"固定模型对照","固定缺测掩码与模型\n比较水印前后的任务误差")]:
    card(x, 492, 470, 223, title, body, ORANGE)
takeaway("整体数值误差相近，也可能产生不同科学结果；需要针对性对照。")

new("MHW：以阈值、持续时间和间隔定义事件", "案例一｜Marine Heatwave（海洋热浪）", "依据：Hobday等人的识别规则；marineheatwaves.org及作者marineHeatWaves实现。",
    "本研究按完整序列识别事件，非未来预报。温度须严格高于逐日第90百分位阈值，至少连续5天。"
    "两个已经满足持续条件的事件，间隔不超过2天则合并，间隔日可低于阈值。事件类别取事件内最高逐日等级。\n"
    "https://www.marineheatwaves.org/mhw-overview.html\nhttps://github.com/ecjoliver/marineHeatWaves/blob/master/marineHeatWaves.py", "六")
for x,title,body in [(65,"当地、当季阈值","海温严格高于\n对应日期的第90百分位阈值"),(565,"持续至少5天","连续超阈值天数\n达到5天才形成事件"),(1065,"短间隔合并","两个合格事件之间\n间隔不超过2天时合并")]:
    card(x, 220, 470, 245, title, body)
table(["结果类型", "评价内容"], [["事件边界","开始日期、结束日期、持续天数"],["强度与等级","相对气候均值的峰值、平均、累计强度及事件类别"]], [330,1140], y=515, row_h=70, head_h=60)
takeaway("一次单日跨阈值不足以构成MHW；必须结合前后完整时间序列。")

new("MHW逐日阈值：历史分位数与日历平滑", "案例一｜阈值计算", "报告图4；1982—2011年固定气候参考期；定义和数值已经复算。",
    "每个格点单独计算。以目标日为中心前后各5天，从30个参考年合并样本，先求90百分位，再按日历日做31天循环平均。"
    "不是先把温度平均31天再求分位数。案例1月2日326个样本，因为1982年窗口缺少1981年末4天。"
    "未平滑值29.469999℃，最终阈值29.580805790430354℃。2月29日分位数由相邻两日均值插值。", "六", "F6_mhw_threshold_computation")
for i,(title,body) in enumerate([("① 历史样本","每年前后各5天\n合并30年数据"),("② 求分位数","每个日历日\n求第90百分位数"),("③ 日历平滑","前后各15天\n共31个分位数求均值"),("④ 识别事件","SST > 当天阈值\n再检查连续天数")]):
    card(65+i*375, 220, 345, 230, title, body)
    if i<3: arrow(414+i*375, 330, 435+i*375,330)
card(65, 510, 710, 210, "1月2日未平滑分位数", "326个可用样本\nq90 = 29.469999℃")
card(815, 510, 720, 210, "1月2日最终阈值", "12月18日—1月17日的分位数均值\nθ = 29.580806℃", ORANGE)
takeaway("原始数据与水印数据共用历史阈值；不根据测试年度重新估计。")

new("MHW水印前后：温度接近，事件起点改变", "案例一｜HGW · 南纬17.625°、东经146.625°", "报告图5；实际18日温度，2023-12-28—2024-01-14；事件识别采用完整序列。",
    "两幅图使用相同的日期和温度范围。浅色面积标示完整识别的事件及相对气候均值的强度。"
    "水印前为1月3—11日，水印后为1月2—11日。12月30日虽然超阈值，未连续5天，不单独构成事件。", "六", "F7_mhw_temperature_comparison")
text("水印前：1月3—11日，9天", 90, 200, 690, bold=True, color=BLUE)
text("水印后：1月2—11日，10天", 850, 200, 690, bold=True, color=ORANGE)
chart(chart_groups["MHW"][0], 65, 263, 710, 430)
chart(chart_groups["MHW"][1], 825, 263, 710, 430)
legend([("海温SST",BLUE,False),("MHW阈值",TEAL,True),("气候均值",MUTED,True)], 280, 708, step=360)
takeaway("约0.01℃的输入变化，结合完整事件规则，使这次事件提前1天。")

new("MHW对照：恢复跨阈值修改，事件日期恢复", "案例一｜局部温度与事件日历", "报告图5局部图、图6；恢复189处跨阈值修改后，水印仍能检测。",
    "左图只缩小坐标范围，不放大扰动或平移数据。1月2日原始约29.580℃，阈值29.580806℃，水印后约29.590℃。"
    "右侧日历为1月1—12日。恢复全部189处跨阈值修改，整份数据MHW日期变化从239格点日降到0。"
    "但此事件累计强度为11.887262℃·天，并未回到原始11.797262℃·天。", "六", "F2_mhw_event_calendar")
text("局部放大：1月1—3日", 90, 201, 680, bold=True)
chart(chart_groups["MHW"][2], 65, 265, 700, 370)
legend([("原始",BLUE,False),("水印",ORANGE,False),("阈值",TEAL,True)], 150, 651, step=200)
text("事件日历：2024年1月", 830, 201, 675, bold=True)
jan=[r for r in timelines if r["cell"] == "598" and "2024-01-01" <= r["date"] <= "2024-01-12"]
assert len(jan)==12
for j,(k,label,col) in enumerate([("original","原始：9天",BLUE),("marked","水印：10天",ORANGE),("restore_MHW","恢复后：9天",BLUE)]):
    yy=270+j*105
    text(label,830,yy,675,color=col)
    for i,r in enumerate(jan):
        on=float(r[k+"_member"])==1
        rect(830+i*55,yy+44,45,30,col if on else WHITE,col if on else GRID,radius=2)
for i in range(12): text(str(i+1),830+i*55,596,45,"chart_label",align="center",color=MUTED)
text("日期变化：239个格点日 → 0",830,660,675,bold=True,color=ORANGE)
takeaway("日期恢复不等于所有科学量恢复：累计强度仍有差异。")

new("MHW多指标：同一事件并非所有结果都改变", "案例一｜连续指标与事件边界", "报告：第六节；强度相对固定气候均值，累计强度单位为℃·天。",
    "新增的一天较弱，所以平均强度下降；累计强度因事件更长而增加。峰值变化与整份数据多处修改有关。"
    "这几个指标是同一个事件的相关描述，不是多个独立任务。事件类别保持一级，同时保留不变结果。", "六")
e0,e1=audit["selected_event"]["original"],audit["selected_event"]["marked"]
table(["科学结果","原始数据","加水印后"],[["开始日期","1月3日","1月2日"],["结束日期","1月11日","1月11日"],
      ["持续时间","9天","10天"],["峰值强度（℃）","1.443758","1.453758"],["平均强度（℃）","1.310807","1.293892"],
      ["累计强度（℃·天）","11.797262","12.938921"],["事件类别","一级","一级"]], [390,290,290], y=210, row_h=65, head_h=60)
card(1070,210,465,270,"为什么均值下降？","事件新纳入较弱的一天，\n统计时间范围发生改变。",ORANGE)
card(1070,515,465,210,"保留不变结果","结束日期与事件类别保持；\n不能预设所有指标都改变。")
takeaway("0.01℃是本例的实际扰动，不是通用的“科学不可用”阈值。")

new("DHW：筛选HotSpot，再累积84天", "案例二｜Degree Heating Week · 单位℃·周", "依据：NOAA Coral Reef Watch方法说明第6节；报告第七节。",
    "DHW保留NOAA原术语，不另造正式中文译名。它衡量珊瑚白化相关热胁迫的累积程度。"
    "MMM是12个月气候均温最大值，固定历史参考。HS=max(SST−MMM,0)，HS≥1℃时计入整个HS，而不是HS−1。"
    "窗口含当天及前83天，除以7把℃·天变成℃·周。此处在OISST上计算，不是NOAA官方海温产品的发布值。\n"
    "https://coralreefwatch.noaa.gov/product/5km/methodology.php", "七")
for i,(title,body) in enumerate([("① 温度异常","MMM：12个月气候均温的最大值\nHS = max(SST − MMM, 0)"),("② 阈值筛选","HS ≥ 1℃：计入整个HS\nHS < 1℃：计入0"),("③ 时间累积","84天计入值求和，再除以7\n单位换算为℃·周\n窗口包括当天及前83天")]):
    card(65+i*500,225,470,275,title,body)
text("7天HS=1℃，其余77天不计入 → DHW=1℃·周",95,555,1410,bold=True,color=BLUE)
bullets(["本次比较DHW≥4与DHW≥8的两个状态。", "阈值状态变化不能单独证明珊瑚实际白化或生态损害。"],95,625,1410,gap=12)
takeaway("DHW保留过去84天的信息；当天HS为0时，DHW仍可能大于0。")

new("DHW案例：约0.01℃的修改触发计入规则", "案例二｜HGW · 南纬16.625°、东经146.875°", "报告图7；固定MMM=28.530011℃；后续变化由84天窗口内多处修改共同产生。",
    "1月8日水温从约29.530变29.540℃，HotSpot由0.999988变1.009988，计入量从0变1.009988℃。"
    "不连续性来自筛选规则，海水没有额外升温1℃。2月5日DHW3.969962→4.134246；2月25日7.875642→8.064212℃·周。", "七", "F3_dhw_rule_and_values")
table(["1月8日的变量","原始数据","加水印后"],[["海温（℃）","约29.530","约29.540"],
      ["HotSpot（℃）","0.999988","1.009988"],["当日计入值（℃）","0","1.009988"]], [580,445,445], y=190,row_h=59,head_h=60)
text("2月5日：跨过4℃·周",90,456,680,bold=True)
text("2月25日：跨过8℃·周",850,456,680,bold=True)
chart(chart_groups["DHW"][0],65,506,710,231)
chart(chart_groups["DHW"][1],825,506,710,231)
takeaway("计入量跳变发生在计算规则中；后续DHW差异不能只归因于1月8日。")

new("DHW对照：完整窗口与扰动时间都重要", "案例二｜恢复对照与时间平移", "报告：第七节；时间平移对照不能作为新的成功水印配置。",
    "恢复对应完整窗口后，两个示例日期DHW回到原值，但整份数据仍有另一处DHW≥8状态变化。"
    "同一扰动向后平移91天，保持每格点扰动分布、规模和数量，日期与DHW变化减少，但水印未检出。"
    "机制分析需保留局部恢复以外的失败，不能只讲成功结果。", "七")
card(65,215,710,260,"恢复完整84天窗口","两处示例DHW回到原值。\n整份数据仍有另一处DHW≥8变化。\n局部恢复不等于全部结果恢复。")
card(825,215,710,260,"扰动向后平移91天","修改分布与数量保持。\n科学结果的变化数量减少。\n但水印检测失败。",ORANGE)
table(["变化数量（格点日）","原水印","平移91天后"],[["MHW日期标记","239","161"],["DHW≥4 / DHW≥8","252 / 314","10 / 19"]], [760,355,355],y=525,row_h=70,head_h=60)
takeaway("时间位置改变了科学影响；机制有效与水印有效需要分别判断。")

new("固定POD重建：用可见位置估计隐藏海温", "案例三｜有文献依据的下游任务", "依据：Everson & Sirovich（1995）；Beckers等（2006）§3；报告第八节。",
    "POD是Proper Orthogonal Decomposition，可理解为面积加权PCA/SVD学习空间基。正则化最小二乘从可见位置求系数。"
    "模型训练1990—2009、验证2010—2013；测试2022。固定64维基、气候均值和正则参数规则0.01，每份输入仍重新求系数。"
    "隐藏Niño3.4区域500格点，保留43719可见格点；相同缺测掩码、相同原始参照。隐藏原值仅评分不进求解器。"
    "借用人工隐藏已知值与RMS误差的评价思路，不是完整DINEOF复现。\n"
    "https://empslocal.ex.ac.uk/people/staff/reverson/archive/pubs/gappy-abs.html\nhttps://os.copernicus.org/articles/2/183/2006/os-2-183-2006.pdf#page=3", "八")
card(65,215,710,165,"POD：本征正交分解","面积加权PCA/SVD → 64维空间基")
card(825,215,710,165,"重建推理","部分可见温度 → 最小二乘系数 → 隐藏温度")
for y,label,col in [(445,"原始输入",BLUE),(560,"水印输入",ORANGE)]:
    rect(65,y,320,75,WHITE,GRID);text(label,85,y+18,280,bold=True,color=col,align="center")
    arrow(390,y+36,435,y+36)
    rect(445,y,540,75,WHITE,GRID);text("相同可见位置 → 同一固定模型",465,y+18,500,align="center")
    arrow(990,y+36,1035,y+36)
    rect(1045,y,490,75,WHITE,GRID);text("500个隐藏位置的重建值",1065,y+18,450,align="center")
text("两份输出均对未加水印的隐藏原值评分；隐藏原值不进入推理。",85,688,1430)
takeaway("这是同一周的模拟缺测重建，不是预测未来，也不是独立实测真值验证。")

new("固定重建结果：本例水印附加影响很小", "案例三｜GAHSW · 2022年全部52周 · 固定500个缺测位置", "报告图8；64位消息、BER=0，检测与输入约束通过；数值已由保存系数复算。",
    "上图是500格点的区域平均温度，黑线为原始产品参照、蓝橙为水印前后的重建，几乎重合。"
    "全年RMSE为0.450627744→0.450629511℃，增量约1.77e-6℃。RMSE对全部500×52个隐藏值计算，不是区域均值误差。"
    "下图是逐周RMSE变化，正负都有。两份重建输出之间RMS=0.000027180℃，不等于精度损失。", "八", "F5_fixed_reconstruction")
legend([("原始参照",INK,False),("水印前重建",BLUE,False),("水印后重建",ORANGE,True)],130,196,step=285)
chart(chart_groups["POD"][0],65,240,960,295)
text("逐周RMSE变化：水印后 − 水印前",90,555,920,bold=True)
chart(chart_groups["POD"][1],65,609,960,140)
card(1070,210,465,230,"全年隐藏值的RMSE","水印前：0.450627744℃\n水印后：0.450629511℃")
card(1070,475,465,240,"RMSE增量","+0.000001767℃\n\n500格点 × 52周全部参与评分",ORANGE)
takeaway("原有重建误差约0.45℃；不能把微小输出变化直接说成严重精度损失。")

new("三个案例共同回答：改变什么、为什么、到哪里为止", "研究点二的发现与边界", "报告：第六至八节；案例为解释性选例，不能估计总体发生概率。",
    "阈值案例支持小扰动在特定边界可改变事件；累积案例强调时间窗口；重建案例保留影响很小的反例。"
    "三者都不自动给出业务可用性判定。POD误差分解ΔMSE=平均δ²+2平均eδ解释误差可能上升或下降。", "六、七、八")
table(["案例","发现与依据","适用边界"],[
    ["MHW阈值","约0.01℃跨阈值，起点提前1天；\n恢复跨阈值修改后日期恢复。","依赖完整事件规则与气候基准；\n日期恢复不等于强度全部恢复。"],
    ["DHW累积","筛选不连续，影响进入84天窗口；\n窗口恢复与时间平移提供对照。","多个修改共同产生结果；\n状态变化不直接证明生态损害。"],
    ["固定POD","同一缺测条件下RMSE仅微增；\n保留水印影响很小的案例。","只支持当前数据、模型与配置；\n不推定全部用途可用。"]], [260,605,605],row_h=145,head_h=65)
takeaway("科学结果保持需要按用途定义，失败与保持案例都构成benchmark证据。")

new("已完成内容：从方法覆盖到机制证据", "工作进展", "报告：第九节；已有工作，不表示所有方法都满足同一用途要求。",
    "强调目前有可运行方法、任务协议、全任务结果、代表重复、机制对照和论文主体。"
    "生成数据、POD/LSTM等结果已存在，但这次主讲三个海温案例。后续应把最新批次汇总进统一主表，减少版本间拼接。", "九")
table(["工作","当前已完成"],[
    ["研究结构","联合评价与机制分析两个研究点，围绕科学用途适用性。"],
    ["方法覆盖","33项方法集合，涵盖数值、科学与生成数据水印。"],
    ["三维评价","检测、MHW/DHW、固定POD/LSTM及生成数据评价。"],
    ["重复与对照","代表配置重复；阈值恢复、窗口、时间与固定模型对照。"],
    ["研究输出","用途对比、失败解释、数据和代码，以及论文主体初稿。"]], [340,1130],row_h=85,head_h=65)
takeaway("下一阶段重点是统一论文证据和结论，再围绕明确缺口补充实验。")

new("最新三项：保留检测失败与约束失败", "补充方法的日尺度任务结果", "来源：remaining3_full_tasks_v23/summary.json；每项27份已有水印数据。",
    "GADEW27份均通过联合检查，MHW日期7份、DHW两个状态11份保持。Biomedical27份检测成功但预算和输入约束都失败。"
    "MIC6份检测成功且联合检查通过，但没有同时满足科学保持要求的结果。通过次数已包括检测、预算与输入约束，不能理解为未通过配置没有计算科学指标。", "九")
rows=[]
for code,display in [("ga","GADEW"),("bio","Biomedical"),("mic","MIC")]:
    r=next(a for a in latest["aggregate"] if a["branch"]=="daily" and a["method"]==code)
    rows.append([display,f"{r['n']}",f"{r['detected']}/{r['n']}",f"{r['joint']}/{r['n']}",f"{r['MHW_joint']}/{r['n']}",f"{r['DHW48_joint']}/{r['n']}"])
table(["方法","数量","检出","联合检查\n通过","MHW日期\n保持","DHW状态\n保持"],rows,[295,125,230,290,265,265],row_h=95,head_h=95)
bullets(["Biomedical：检测成功，但误差与输入约束失败。", "MIC：部分结果检出；仍未满足所列科学保持要求。"],95,635,1410,gap=15)
takeaway("失败是有效评价结果；结论指向当前配置和失败环节。")

new("下一步：围绕论文主张补齐证据", "研究计划与优先级", "报告：第九节；新增数据时期和重复数量由待支持的结论决定。",
    "第一优先把全方法与失败解释并入论文统一主表，第二检查代表案例分布位置，第三按缺口开展预先确定规则的补充验证。"
    "只有在提出跨领域主张时再增加对应数据与任务，不为数量而机械扩张。", "九")
table(["优先级","具体工作","完成标志"],[
    ["1","统一论文方法—结果—讨论与主表","方法数量、条件、结果与来源一致"],
    ["2","检查代表案例在完整结果中的位置","变化分布、容差敏感性与不变案例齐全"],
    ["3","针对明确证据缺口补充验证","预先确定新时期、对照因素与重复数"],
    ["4","按论文主张扩展数据与任务","跨领域结论具备对应数据和任务支撑"]], [150,660,660],row_h=105,head_h=65)
takeaway("优先做深已有证据，并让每项结论与实验条件一一对应。")

new("本次汇报的结论与待讨论问题", "正文结束｜附录包含方法介绍、计算细节与参考来源", "报告：第一节、第九节；全部结果限定在实际验证的条件内。",
    "最后总结：水印可检测、数值扰动小、科学结果保持是不同性质。两个研究点构成一个benchmark：联合评价提供结果，机制分析解释边界。"
    "讨论重点为贡献组织是否清晰，以及下一阶段做深海温还是扩展跨领域证据。附录可按问题跳转，不需要逐页讲。", "一、九")
card(65,215,1470,175,"已有结论","水印检测成功、数值误差较小与科学结果保持需要分别验证。\n存在改变科学判断的情况，也存在影响较小、满足指定要求的配置。")
card(65,440,710,255,"讨论一｜研究贡献","联合评价与机制分析的组织，\n是否足以突出benchmark贡献？")
card(825,440,710,255,"讨论二｜证据扩展","下一步优先做深海温用途证据，\n还是增加跨领域验证对象？",ORANGE)
takeaway("方法选择的依据应是指定用途下的证据，而不是单一误差或检出分数。")

MAIN_COUNT = len(SLIDES)
assert MAIN_COUNT == 26

# Appendices: every method in the report, plus calculation details and references.
method_rows=[]
for s in report.splitlines():
    if re.match(r"\| [NSG]\d\d \|",s):
        method_rows.append([v.strip() for v in s.strip().strip("|").split("|")])
assert len(method_rows)==33
groups=[("数值与关系型方法（1/3）",method_rows[:6]),("数值与关系型方法（2/3）",method_rows[6:12]),
        ("数值与关系型方法（3/3）",method_rows[12:18]),("科学数据方法（1/2）",method_rows[18:23]),
        ("科学数据方法（2/2）",method_rows[23:28]),("生成数据方法",method_rows[28:])]
for name,rows in groups:
    new("方法覆盖｜"+name,"附录｜按文献研究对象介绍算法思想","报告：第三节；33项方法资料表提供论文与实现结果入口。",
        "本页逐项来自报告的方法介绍。算法思想与本项目实验数值分别查阅资料表及全任务结果，不能将说明当成原论文全部实验的逐项复现。\n"
        +"\n".join(" | ".join(r) for r in rows),"三",appendix=True)
    table(["编号","方法","核心算法思想"],rows,[120,350,1000],y=205,row_h=88 if len(rows)==6 else 103,head_h=60)

new("计算细节与复算入口", "附录｜主图中的数字如何得到", "报告：第六至八节；详细公式、边界处理和数据哈希见报告及复算记录。",
    "MHW线性分位数：h=0.9(N−1)，j=floor(h)，f=h−j，q=(1−f)S[j]+fS[j+1]。2月29日q由相邻日均值计算，随后31天循环平滑。"
    "DHW MMM：1985—2012逐年月均，按月份拟合线性斜率，参考均值调整到1988.285714年，在12月中取最大。"
    "POD：a=argmin ||W_O^(1/2)(Φ_Oa−(y_O−μ_O))||²+λ||a||²，λ=.01 trace(Φ_OᵀW_OΦ_O)/64。"
    "全年RMSE先对500格点×52周的面积加权平方误差求平均，再开方；不是逐周RMSE平均。"
    "复算文件：definition_audit.json、mhw_threshold_steps.csv、reconstruction_before_after.csv、reconstruction_before_after_audit.json。", "六、七、八",appendix=True)
table(["模块","关键计算","本地复算文件"],[
    ["MHW","先求每日90百分位数；\n再做31个日历日循环平均。","mhw_threshold_steps.csv\ndefinition_audit.json"],
    ["DHW","固定MMM；HS≥1时计入整个HS；\n84日求和后除以7。","definition_audit.json\naudit.json"],
    ["POD","固定64维基；可见数据求系数；\n在同一隐藏原值上计算RMSE。","reconstruction_before_after.csv\nreconstruction_before_after_audit.json"]], [170,600,700],row_h=145,head_h=65)
takeaway("完整公式、边界处理与来源记录保存在报告和演讲者备注中。")

new("参考文献与实验数据来源", "附录｜领域定义、任务依据与实验结果", "来源沿用报告参考资料；完整网址与本地路径均保存在本页演讲者备注。",
    "领域定义：\nhttps://www.marineheatwaves.org/mhw-overview.html\nhttps://github.com/ecjoliver/marineHeatWaves/blob/master/marineHeatWaves.py\n"
    "https://coralreefwatch.noaa.gov/product/5km/methodology.php\nhttps://repository.library.noaa.gov/view/noaa/27480/noaa_27480_DS1.pdf\n"
    "任务与算法：\nhttps://empslocal.ex.ac.uk/people/staff/reverson/archive/pubs/gappy-abs.html\nhttps://os.copernicus.org/articles/2/183/2006/\n"
    "AK：\nhttps://www.vldb.org/conf/2002/S05P03.pdf\n"
    "本地：docs/RP1_Research_Overview.md；docs/RP1_Experimental_Results_Overview.md；results/rp1_remaining3_full_tasks_v23/literature33_status.csv；"
    "results/rp1_full_task_extension_v21/main25_shared_periods.md；results/rp1_remaining3_full_tasks_v23/report.md；"
    "reports/rp1_group_meeting_20261022/audit.json；definition_audit.json；reconstruction_before_after_audit.json。", "参考资料",appendix=True)
table(["用途","主要来源"],[
    ["MHW定义与实现","Hobday等的识别规则；海洋热浪工作组；作者实现"],
    ["DHW定义与产品方法","NOAA Coral Reef Watch；Skirving等（2020）"],
    ["固定基与部分数据重建","Everson & Sirovich（1995），JOSA A"],
    ["海温重建与误差评价","Beckers、Barth与Alvera-Azcárate（2006），Ocean Science"],
    ["方法与实验结果","33项方法资料表、全任务比较、重复与案例复算记录"]], [440,1030],row_h=95,head_h=60)


def font_frame(tf, pt, color, bold):
    for p in tf.paragraphs:
        p.font.name=FONT; p.font.size=Pt(pt); p.font.bold=bold
        p.font.color.rgb=RGBColor.from_string(color)
        for run in p.runs:
            run.font.name=FONT; run.font.size=Pt(pt); run.font.bold=bold
            run.font.color.rgb=RGBColor.from_string(color)
            rp=run._r.get_or_add_rPr(); rp.set("lang","zh-CN")
            for tag in ("a:ea","a:cs"):
                el=rp.find("{http://schemas.openxmlformats.org/drawingml/2006/main}"+tag[2:])
                if el is None: el=OxmlElement(tag);rp.append(el)
                el.set("typeface",FONT)


def normalize_fonts(entries):
    for name,data in list(entries.items()):
        if name.startswith("ppt/") and name.endswith(".xml"):
            tree=etree.fromstring(data)
            for el in tree.iter():
                if "typeface" in el.attrib: el.set("typeface",FONT)
            entries[name]=etree.tostring(tree,xml_declaration=True,encoding="UTF-8",standalone=True)
        elif name.startswith("ppt/embeddings/") and name.endswith(".xlsx"):
            with zipfile.ZipFile(io.BytesIO(data)) as z: wb={n:z.read(n) for n in z.namelist()}
            tree=etree.fromstring(wb["xl/styles.xml"])
            for el in tree.findall(".//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}font/{http://schemas.openxmlformats.org/spreadsheetml/2006/main}name"):
                el.set("val",FONT)
            wb["xl/styles.xml"]=etree.tostring(tree,xml_declaration=True,encoding="UTF-8",standalone=True)
            buf=io.BytesIO()
            with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
                for n,b in wb.items():z.writestr(n,b)
            entries[name]=buf.getvalue()


def build():
    prs=Presentation();prs.slide_width=Inches(16);prs.slide_height=Inches(9)
    prs.core_properties.title="RP1完整版组会汇报"
    prs.core_properties.subject="科学用途联合评价、方法覆盖、重复实验与机制案例"
    prs.core_properties.author=""
    preview=OUT/"版式预览_替代字体.pdf"
    c=canvas.Canvas(str(preview),pagesize=(W,H))
    charts=[];issues=[];shape_roles=[]
    for sn,sl in enumerate(SLIDES,1):
        ps=prs.slides.add_slide(prs.slide_layouts[6]);ps.name=f"{sn:02d} {sl['title']}"
        roles=[]
        for oi,ob in enumerate(sl["items"]):
            kind=ob["kind"]
            if kind!="line":
                if ob["x"]<0 or ob["y"]<0 or ob["x"]+ob["w"]>W+.1 or ob["y"]+ob["h"]>H+.1:
                    issues.append(f"{sn}: out of slide {ob}")
            if kind=="rect":
                sh=ps.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if ob["radius"] else MSO_SHAPE.RECTANGLE,
                                       *(Inches(ob[k]/100) for k in ("x","y","w","h")))
                if ob["radius"]:sh.adjustments[0]=min(.15,ob["radius"]/min(ob["w"],ob["h"]))
                sh.fill.solid();sh.fill.fore_color.rgb=RGBColor.from_string(ob["fill"])
                if ob["stroke"]:sh.line.color.rgb=RGBColor.from_string(ob["stroke"]);sh.line.width=Pt(ob["lw"]*.72)
                else:sh.line.fill.background()
            elif kind=="line":
                sh=ps.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,*(Inches(ob[k]/100) for k in ("x1","y1","x2","y2")))
                sh.line.color.rgb=RGBColor.from_string(ob["color"]);sh.line.width=Pt(ob["lw"]*.72)
                if ob["dash"]:sh.line.dash_style=MSO_LINE_DASH_STYLE.DASH
            elif kind=="text":
                tw=pdfmetrics.stringWidth(ob["s"],"SCBold" if ob["bold"] else "SCRegular",ob["size"])
                if tw>ob["w"]+1:issues.append(f"{sn}: text exceeds width {ob['s']}")
                sh=ps.shapes.add_textbox(*(Inches(ob[k]/100) for k in ("x","y","w","h")))
                tf=sh.text_frame;tf.clear();tf.word_wrap=False;tf.auto_size=MSO_AUTO_SIZE.NONE
                tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0;tf.vertical_anchor=MSO_ANCHOR.TOP
                p=tf.paragraphs[0];p.space_before=p.space_after=Pt(0);p.line_spacing=1.0
                p.alignment={"left":PP_ALIGN.LEFT,"center":PP_ALIGN.CENTER,"right":PP_ALIGN.RIGHT}[ob["align"]]
                p.add_run().text=ob["s"];font_frame(tf,ob["pt"],ob["color"],ob["bold"])
                roles.append(dict(shape_id=sh.shape_id,role=ob["role"],pt=ob["pt"],text=ob["s"]))
            else:
                ch=figures.chart_native(ps,ob);sh=ps.shapes[-1]
                for ax in (ch.category_axis,ch.value_axis):
                    ax.tick_labels.font.size=Pt(SIZES["chart_label"])
                    if ax.has_title:font_frame(ax.axis_title.text_frame,SIZES["chart_label"],INK,False)
                charts.append(dict(slide=sn,shape_id=sh.shape_id,spec=ob))
            sh.name=f"s{sn:02d}_{oi:03d}_{ob.get('role',kind)}"
            if kind=="chart":figures.qa_chart(c,ob)
            else:figures.draw_primitive(c,ob)
        # Detect intersections between actual text boxes, not intentional shapes and backgrounds.
        tt=[ob for ob in sl["items"] if ob["kind"]=="text" and ob["s"]]
        for i,a in enumerate(tt):
            for b in tt[i+1:]:
                dx=min(a["x"]+a["w"],b["x"]+b["w"])-max(a["x"],b["x"])
                dy=min(a["y"]+a["h"],b["y"]+b["h"])-max(a["y"],b["y"])
                if dx>8 and dy>3:issues.append(f"{sn}: text overlap {a['s']} / {b['s']}")
        notes=sl["notes"]+"\n\n报告对应章节："+sl["report_section"]+"。\n来源："+sl["source"]
        ps.notes_slide.notes_text_frame.text=notes
        font_frame(ps.notes_slide.notes_text_frame,14,INK,False)
        shape_roles.append(roles);c.showPage()
    c.save();prs.save(PPT)
    with zipfile.ZipFile(PPT) as z:entries={n:z.read(n) for n in z.namelist()}
    normalize_fonts(entries)
    with zipfile.ZipFile(PPT,"w",zipfile.ZIP_DEFLATED) as z:
        for n,b in entries.items():z.writestr(n,b)
    reopened=Presentation(PPT)
    assert len(reopened.slides)==34
    font_sizes={"title":set(),"body":set()}
    for sl,roles in zip(reopened.slides,shape_roles):
        assert sum(r["role"]=="title" for r in roles)==1
        assert sl.notes_slide.notes_text_frame.text
        for r in roles:
            sh=next(s for s in sl.shapes if s.shape_id==r["shape_id"])
            for p in sh.text_frame.paragraphs:
                for run in p.runs:
                    assert run.font.name==FONT and run.font.size.pt==r["pt"]
                    if r["role"] in font_sizes:font_sizes[r["role"]].add(run.font.size.pt)
    for item in charts:
        sh=next(s for s in reopened.slides[item["slide"]-1].shapes if s.shape_id==item["shape_id"])
        assert [str(c.label) for c in sh.chart.plots[0].categories]==item["spec"]["categories"]
        for actual,expected in zip(sh.chart.series,item["spec"]["series"]):
            assert actual.name==expected["name"] and len(actual.values)==len(expected["values"])
            for a,b in zip(actual.values,expected["values"]):
                assert (a is None and b is None) or (a is not None and b is not None and math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12))
    typefaces=set();workbooks=[]
    with zipfile.ZipFile(PPT) as z:
        assert z.testzip() is None
        assert not any(n.startswith("ppt/media/") for n in z.namelist())
        for n in z.namelist():
            if n.endswith(".xml"):
                tree=etree.fromstring(z.read(n));typefaces.update(e.get("typeface") for e in tree.iter() if "typeface" in e.attrib)
            if n.startswith("ppt/embeddings/") and n.endswith(".xlsx"):workbooks.append(n)
    assert typefaces=={FONT} and font_sizes=={"title":{32.0},"body":{22.0}}
    assert len(workbooks)==len(charts)==7
    expected_figures={Path(n).stem for n in re.findall(r"^!\[[^\]]*\]\(([^)]+)\)",report,re.M)}
    assert set(FIGURE_COVERAGE)==expected_figures
    SOURCES[str(Path(__file__).relative_to(ROOT))]=digest(Path(__file__))
    checks=dict(slides=len(SLIDES),main_slides=MAIN_COUNT,appendix_slides=len(SLIDES)-MAIN_COUNT,
                font=FONT,title_pt=32,body_pt=22,all_title_and_body_runs_verified=True,
                editable_native_charts=len(charts),embedded_workbooks=len(workbooks),raster_images=0,
                chart_values_and_categories_verified=True,all_33_methods_in_appendix=True,
                report_figure_coverage=FIGURE_COVERAGE,all_slides_have_speaker_notes=True,
                layout_issues=issues,source_sha256=SOURCES,pptx_sha256=digest(PPT),
                preview="Same-layout QA with Noto Sans SC; not a PowerPoint render. Microsoft YaHei declared, not embedded.")
    (OUT/"validation.json").write_text(json.dumps(checks,ensure_ascii=False,indent=2))
    (OUT/"layout.json").write_text(json.dumps(SLIDES,ensure_ascii=False,indent=2))
    (OUT/"chart_data.json").write_text(json.dumps(charts,ensure_ascii=False,indent=2))
    (OUT/"slide_outline.json").write_text(json.dumps([dict(page=i+1,**{k:v for k,v in s.items() if k!="items"}) for i,s in enumerate(SLIDES)],ensure_ascii=False,indent=2))
    pdf=pymupdf.open(preview)
    for i,page in enumerate(pdf):
        page.get_pixmap(matrix=pymupdf.Matrix(.9,.9)).save(OUT/f"page_{i+1:02d}.png")
    for start in range(0,len(pdf),8):
        sheet=Image.new("RGB",(1640,1880),"#DCE5ED")
        for j in range(min(8,len(pdf)-start)):
            im=Image.open(OUT/f"page_{start+j+1:02d}.png").convert("RGB");im.thumbnail((800,450))
            sheet.paste(im,(10+j%2*820,10+j//2*470))
        sheet.save(OUT/f"overview_{start+1:02d}_{min(start+8,len(pdf)):02d}.png")
    print(json.dumps({"pptx":str(PPT),"slides":len(SLIDES),"title_pt":32,"body_pt":22,"layout_issues":issues},ensure_ascii=False))
    if issues:raise SystemExit("Fix layout issues before delivery")


if __name__=="__main__":build()
