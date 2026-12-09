"""Replay the plotted evidence and export Chinese slides from existing results.

No new embedding, detection, model training or change to frozen experiment files.
Run with a Python environment containing numpy, scipy and matplotlib.
"""
from pathlib import Path
import csv
import hashlib
import json
import math
import os

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/rp1_group_meeting_20261022"
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(OUT / ".mplconfig"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle, FancyBboxPatch
from scipy.stats import beta

SRC = ROOT / "reports/rp1_paper_evidence_v18"
RUNS = ROOT / "results/rp1_boundary_validation_v14/runs"
SOURCES = {}
BLUE, ORANGE, INK, MUTED = "#17668D", "#C85C2A", "#183347", "#567083"
PALE, BG, GRID = "#FBECE4", "#F5F8FB", "#D7E2E9"


def register(path):
    SOURCES[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def rows(path):
    with register(path).open() as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(register(path).read_text())


def near(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-10), (a, b)


def membership(values, thresholds):
    # Separate scalar replay of duration qualification and <=2-day gap merging.
    runs, start = [], None
    for i, exceeds in enumerate([a > b for a, b in zip(values, thresholds)] + [False]):
        if exceeds and start is None:
            start = i
        if not exceeds and start is not None:
            if i - start >= 5:
                runs.append((start, i - 1))
            start = None
    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] - 1 <= 2:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    result = np.zeros(len(values), dtype=int)
    for a, b in merged:
        result[a:b + 1] = 1
    return result, merged


def audit():
    register(Path(__file__).resolve())
    read(ROOT / "configs/rp1/boundary_validation_v14/protocol.json")
    table = rows(SRC / "tables/T2b_repeats.csv")
    repetitions, checks, detail = {}, [], []
    for year in (2024, 2025):
        rr = rows(RUNS / f"daily_{year}/metrics.csv")
        for point in ("ak_0", "nshgw_0", "sdhsw_0", "hgw_0"):
            selected = sorted([r for r in rr if r["point"] == point], key=lambda r: int(r["repeat"]))
            assert [int(r["repeat"]) for r in selected] == list(range(30))
            meta = [read(RUNS / f"daily_{year}" / point / f"r{i:03d}/metadata.json") for i in range(30)]
            assert len({m["key_sha256"] for m in meta}) == 30
            assert len({m["packed_sha256"] for m in meta}) == 30
            if point != "ak_0":
                assert len({m["message_hex"] for m in meta}) == 30
            # Identical method parameters for all 30 repetitions.
            assert len({json.dumps(m["parameters"], sort_keys=True) for m in meta}) == 1
            gate = np.array([r["observed_gate"] == "True" for r in selected])
            outcomes = {
                "gate": gate,
                "MHW": gate & np.array([int(r["MHW_changes"]) == 0 for r in selected]),
                "MHW_category": gate & np.array([int(r["MHW_category_changes"]) == 0 for r in selected]),
                "DHW48": gate & np.array([int(r["DHW_ge4_changes"]) == int(r["DHW_ge8_changes"]) == 0 for r in selected]),
            }
            summary = next(r for r in table if r["dataset"] == f"daily_{year}" and r["point"] == point)
            assert sum(r["detected"] == "True" for r in selected) == int(summary["detected"])
            assert int(gate.sum()) == int(summary["gate"])
            for metric in ("MHW", "MHW_category", "DHW48"):
                k = int(outcomes[metric].sum())
                assert k == int(summary[metric + "_joint"])
                lo = 0 if k == 0 else beta.ppf(.025, k, 31 - k)
                hi = 1 if k == 30 else beta.ppf(.975, k + 1, 30 - k)
                near(lo, summary[metric + "_success_CP95_lower"])
                near(hi, summary[metric + "_success_CP95_upper"])
                checks.append(dict(year=year, point=point, metric=metric, successes=k, n=30,
                                   cp95_lower=float(lo), cp95_upper=float(hi)))
            repetitions[year, point] = outcomes
            for i, r in enumerate(selected):
                detail.append({"year": year, "point": point, "repeat": i + 1,
                               **{k: bool(v[i]) for k, v in outcomes.items()},
                               **{k: int(r[k]) for k in ["MHW_changes", "MHW_category_changes", "DHW_ge4_changes", "DHW_ge8_changes"]}})

    timelines = rows(SRC / "cases/full_context_timelines.csv")
    events = read(SRC / "cases/full_context_events.json")["events"]
    sums_checked = 0
    for cell in (598, 650):
        rr = [r for r in timelines if int(r["cell"]) == cell]
        assert len(rr) == 1096
        dates = np.array([r["date"] for r in rr], dtype="datetime64[D]")
        assert np.all(np.diff(dates) == np.timedelta64(1, "D"))
        threshold = [float(r["MHW_threshold_C"]) for r in rr]
        for label in ("original", "marked", "restore_MHW", "restore_DHW"):
            values = [float(r[label + "_SST_C"]) for r in rr]
            member, catalog = membership(values, threshold)
            np.testing.assert_array_equal(member, [int(float(r[label + "_member"])) for r in rr])
            saved = [e for e in events[label] if e["original_cell"] == cell]
            assert [(e["start_index"], e["end_index"]) for e in saved] == catalog
            for e in saved:
                assert e["duration_days"] == e["end_index"] - e["start_index"] + 1
                near(e["mean_anomaly_C"] * e["duration_days"], e["cumulative_intensity_C_days"])
            heat = []
            for value, r in zip(values, rr):
                hs = max(value - float(r["MMM_C"]), 0)
                effective = hs if hs >= 1 else 0
                near(hs, r[label + "_hs"])
                near(effective, r[label + "_heat"])
                heat.append(effective)
            for i in range(83, len(rr)):
                near(sum(heat[i - 83:i + 1]) / 7, rr[i][label + "_dhw"])
                sums_checked += 1

    jan = {label: next(e for e in es if e["original_cell"] == 598 and e["start"].startswith("2024-01"))
           for label, es in events.items()}
    ctrl = read(ROOT / "results/rp1_boundary_validation_v14/controls/daily_2024/hgw_0/r000/restore_MHW_threshold_crossings/metrics.json")
    assert ctrl["detected"] and ctrl["MHW_changes"] == 0
    product = read(ROOT / "results/rp1_grouped_budget_v13/runs/daily_2024/hgw_0/r000/metrics.json")
    assert product["modified_values"] == 47568
    near(product["input_max_C"], .009999999776482582)
    preserved = rows(SRC / "cases/preserved_case.csv")[0]
    assert preserved["MHW_changes"] == preserved["DHW_ge4_changes"] == preserved["DHW_ge8_changes"] == "0"
    assert preserved["MHW_category_changes"] == "1"
    with (OUT / "repeat_outcomes.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=detail[0]); w.writeheader(); w.writerows(detail)
    report = dict(scope="Existing evidence replay and presentation; no new embeddings or detector calls",
                  repeat_groups=8, independently_keyed_outputs=240,
                  conditional_intervals_checked=checks,
                  timeline_cells=2, timeline_days_per_cell=1096,
                  mhw_membership_series_recomputed=8, dhw_explicit_window_sums=sums_checked,
                  selected_event=jan, selected_hgw_product=product, source_sha256=SOURCES)
    (OUT / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return repetitions, timelines, jan


def setup_fonts():
    for name in ("Regular", "Bold"):
        font_manager.fontManager.addfont(str(ROOT / f"artifacts/ppt_background/assets/NotoSansSC-{name}.ttf"))
    plt.rcParams.update({"font.family": "Noto Sans SC", "font.size": 14,
                         "text.color": INK, "axes.labelcolor": INK,
                         "axes.unicode_minus": False, "pdf.fonttype": 42,
                         "svg.fonttype": "path"})


def canvas(title, subtitle):
    fig = plt.figure(figsize=(16, 9), facecolor=BG)
    fig.text(.045, .93, title, fontsize=26, weight="bold")
    fig.text(.045, .88, subtitle, fontsize=13, color=MUTED)
    fig.add_artist(plt.Line2D([.045, .955], [.85, .85], transform=fig.transFigure, color=GRID))
    return fig


def save(fig, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=180, facecolor=BG)
    plt.close(fig)


def repeat_figure(data):
    fig = canvas("同一份数据，换 30 组密钥和消息，结果是否稳定？",
                 "NSHGW 的固定配置 · 每一格对应一次重新嵌入 · 每年 30 次 · 两个年份分别统计")
    names = ["检测与输入约束通过", "海洋热浪日期标记全部保持", "海洋热浪逐日等级全部保持", "DHW ≥4 / ≥8 状态全部保持"]
    keys = ["gate", "MHW", "MHW_category", "DHW48"]
    for y, bottom in [(2024, .52), (2025, .22)]:
        ax = fig.add_axes([.25, bottom, .65, .22]); ax.set_facecolor(BG)
        ax.set_xlim(-.6, 33); ax.set_ylim(3.6, -.6)
        ax.set_yticks(range(4), names, fontsize=12)
        ax.set_xticks([0, 4, 9, 14, 19, 24, 29], ["1", "5", "10", "15", "20", "25", "30"])
        ax.tick_params(length=0, pad=10, labelsize=12)
        ax.spines[:].set_visible(False)
        for j, key in enumerate(keys):
            vals = data[y, "nshgw_0"][key]
            for i, passed in enumerate(vals):
                ax.add_patch(Rectangle((i - .4, j - .34), .8, .68,
                                       facecolor=BLUE if passed else PALE,
                                       edgecolor=BLUE if passed else ORANGE, linewidth=.8))
                if not passed:
                    ax.text(i, j, "×", color=ORANGE, ha="center", va="center", fontsize=12)
            ax.text(30.2, j, f"{int(vals.sum())} / 30", va="center", fontsize=15, weight="bold")
        fig.text(.05, bottom + .235, f"{y} 年输入数据", fontsize=17, weight="bold")
    fig.text(.26, .145, "蓝色实心：满足该行要求     橙色 ×：未满足     横轴：重复编号（1—30）", fontsize=13)
    fig.text(.045, .078, "保持要求：在指定测试范围内，事件日期、等级或状态与原始结果一致；任意一处变化即不满足该行。", fontsize=12)
    fig.text(.045, .045, "首行包含水印检测、负样本测试和输入约束。30 次重复衡量固定数据上的随机嵌入稳定性；不是 30 个独立年份。", fontsize=12, color=MUTED)
    save(fig, "F1_repeat_outcomes")


def card(fig, rect, heading, value, detail, color=BLUE):
    ax = fig.add_axes(rect); ax.axis("off")
    ax.add_patch(FancyBboxPatch((.01, .03), .98, .94, boxstyle="round,pad=0.01,rounding_size=.04",
                              facecolor="white", edgecolor=GRID, transform=ax.transAxes))
    ax.text(.07, .76, heading, fontsize=15, color=MUTED)
    ax.text(.07, .43, value, fontsize=25, weight="bold", color=color)
    ax.text(.07, .17, detail, fontsize=13)


def mhw_figure(timeline, jan):
    point = next(r for r in timeline if r["cell"] == "598" and r["date"] == "2024-01-02")
    fig = canvas("0.01℃ 的修改，让这次海洋热浪提前 1 天开始",
                 "HGW 既有案例 · 2024 年 · 南纬 17.625°，东经 146.625° · 完整时间序列判定后的局部展示")
    card(fig, [.045, .64, .28, .18], "1 月 2 日：原始海温", f"{float(point['original_SST_C']):.3f} ℃", "低于当天阈值：未计入事件")
    card(fig, [.36, .64, .28, .18], "当天的 MHW 判定阈值", f"{float(point['MHW_threshold_C']):.6f} ℃", "历史第 90 百分位数，经 31 天平滑", color=INK)
    card(fig, [.675, .64, .28, .18], "1 月 2 日：加水印后", f"{float(point['marked_SST_C']):.3f} ℃", "增加约 0.01℃：计入这次事件", color=ORANGE)
    ax = fig.add_axes([.25, .33, .62, .235]); ax.set_facecolor(BG)
    rr = [r for r in timeline if r["cell"] == "598" and "2024-01-01" <= r["date"] <= "2024-01-12"]
    for j, (label, color) in enumerate([("original", BLUE), ("marked", ORANGE), ("restore_MHW", BLUE)]):
        for i, r in enumerate(rr):
            active = bool(float(r[label + "_member"]))
            ax.add_patch(Rectangle((i - .43, j - .32), .86, .64,
                                   facecolor=color if active else "white", edgecolor=color if active else GRID))
            if i == 1 and active:
                ax.text(i, j, "+1", ha="center", va="center", color="white", fontsize=14, weight="bold")
        duration = jan[label]["duration_days"]
        ax.text(11.7, j, f"{duration} 天", va="center", weight="bold", fontsize=18, color=color)
    ax.set_xlim(-.6, 13); ax.set_ylim(2.65, -.65)
    ax.set_xticks(range(12), [str(int(r["date"][-2:])) for r in rr]); ax.set_xlabel("2024 年 1 月日期；实心格表示该日属于这次事件", fontsize=12)
    ax.set_yticks(range(3), ["原始数据", "加水印后", "恢复阈值跨越位置后"], fontsize=14)
    ax.spines[:].set_visible(False); ax.tick_params(length=0, pad=10)
    a, b = jan["original"], jan["marked"]
    fig.text(.06, .235, "开始日期  1 月 3 日 → 1 月 2 日", fontsize=18, weight="bold")
    fig.text(.54, .235, "持续时间  9 天 → 10 天", fontsize=18, weight="bold")
    fig.text(.06, .175, f"累计强度  {a['cumulative_intensity_C_days']:.3f} → {b['cumulative_intensity_C_days']:.3f} ℃·天", fontsize=17)
    fig.text(.54, .175, "事件类别  一级 → 一级（保持）", fontsize=17)
    fig.text(.045, .085, "MHW 还要求连续超阈值至少 5 天，并按规则合并短间隔；一次单日跨阈值本身不足以构成事件。", fontsize=12)
    fig.text(.045, .050, "同一份水印数据含多处修改；累计强度变化不能全部归因于 1 月 2 日。恢复对照保持事件日期，强度仍可变化。", fontsize=12, color=MUTED)
    save(fig, "F2_mhw_event_calendar")


def dhw_figure(timeline):
    def at(date):
        return next(r for r in timeline if r["cell"] == "650" and r["date"] == date)
    r = at("2024-01-08")
    fig = canvas("DHW 的突变来自计入规则：海温本身只变了 0.01℃",
                 "同一 HGW 数据 · 南纬 16.625°，东经 146.875° · 按 NOAA CRW 定义计算 OISST 的 DHW")
    fig.text(.055, .785, "规则：HotSpot = max(海温 − MMM, 0)；≥1℃ 才计入，计入的是整个 HotSpot。", fontsize=17)
    fig.text(.055, .737, "DHW = 最近 84 天计入值之和 ÷ 7；单位为 ℃·周。MMM 是固定的最大月均温气候基准。", fontsize=15, color=MUTED)
    ax = fig.add_axes([.055, .47, .89, .22]); ax.axis("off")
    data = [["1 月 8 日输入", "原始数据", "加水印后"],
            ["海温（℃）", f"{float(r['original_SST_C']):.3f}", f"{float(r['marked_SST_C']):.3f}"],
            ["HotSpot（℃）", f"{float(r['original_hs']):.6f}  < 1", f"{float(r['marked_hs']):.6f}  ≥ 1"],
            ["当日计入值（℃）", "0", f"{float(r['marked_heat']):.6f}"]]
    tb = ax.table(cellText=data, cellLoc="center", colWidths=[.36, .32, .32], bbox=[0, 0, 1, 1])
    tb.auto_set_font_size(False); tb.set_fontsize(15)
    for (i, j), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID); cell.set_facecolor("#E5EEF4" if i == 0 else "white")
        if i == 0: cell.set_text_props(weight="bold")
        if i == 3 and j == 2: cell.set_facecolor(PALE); cell.set_text_props(color=ORANGE, weight="bold")
    for date, threshold, pos, ylim in [("2024-02-05", 4, [.10, .18, .32, .21], (3.75, 4.34)),
                                      ("2024-02-25", 8, [.59, .18, .32, .21], (7.65, 8.25))]:
        r = at(date); ax = fig.add_axes(pos); ax.set_facecolor("white")
        vals = [float(r[label + "_dhw"]) for label in ("original", "marked")]
        ax.plot([0, 1], vals, color=GRID, linewidth=2, zorder=1)
        ax.axhline(threshold, color=MUTED, linestyle="--", linewidth=1.4)
        for i, (v, color) in enumerate(zip(vals, [BLUE, ORANGE])):
            ax.scatter(i, v, s=100, color=color, zorder=2)
            ax.annotate(f"{v:.3f}", (i, v), xytext=(0, 12), textcoords="offset points", ha="center", color=color, fontsize=16, weight="bold")
        ax.set_title(f"{date[5:7]} 月 {date[-2:]} 日：跨过 {threshold} ℃·周", fontsize=15, loc="left", pad=10)
        ax.set_xticks([0, 1], ["原始数据", "加水印后"]); ax.set_xlim(-.45, 1.45); ax.set_ylim(*ylim)
        ax.set_ylabel("DHW（℃·周）", fontsize=12); ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=11); ax.yaxis.grid(alpha=.15)
    fig.text(.045, .085, "下方为阈值附近的局部纵轴；两个日期的差值由各自 84 天窗口内多处修改共同产生，不能全归因于 1 月 8 日。", fontsize=12)
    fig.text(.045, .05, "这是计算指标与阈值状态的变化；不代表海水多升温约 1℃，也不直接证明实际生态损害。", fontsize=12, color=MUTED)
    save(fig, "F3_dhw_rule_and_values")


if __name__ == "__main__":
    repetitions, timeline, jan = audit()
    setup_fonts()
    repeat_figure(repetitions)
    mhw_figure(timeline, jan)
    dhw_figure(timeline)
    print(json.dumps({"output": str(OUT), "repeated_products_checked": 240,
                      "mhw_series_recomputed": 8, "dhw_windows_recomputed": 8104,
                      "figures": 3, "formats": ["png", "pdf", "svg"]}, ensure_ascii=False))
