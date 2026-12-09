"""Build supplemental meeting figures and a self-contained HTML reading copy.

Existing experimental arrays and result files are read only. Markdown is the
editable report source; the HTML copy embeds figures for convenient sharing.
"""
from pathlib import Path
import base64
import csv
import hashlib
import html
import json
import re

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from plot_group_meeting_20261022 import ROOT, OUT, BLUE, ORANGE, INK, MUTED, BG, GRID, canvas, save, setup_fonts

REPORT = OUT / "RP1_组会汇报报告_20261022.md"


def box(ax, rect, title, lines, color=BLUE, title_size=17, text_size=13):
    x, y, w, h = rect
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=.015",
                              facecolor="white", edgecolor=GRID, linewidth=1.5))
    ax.text(x + w / 2, y + h * .72, title, ha="center", va="center", fontsize=title_size, color=color, weight="bold")
    ax.text(x + w / 2, y + h * .31, lines, ha="center", va="center", fontsize=text_size, linespacing=1.7)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=17, color=MUTED, linewidth=1.4))


def framework():
    fig = canvas("研究点一：面向科学用途的水印联合评价框架",
                 "输入数据、任务要求和算法配置；联合评价水印功能、科学指标与下游任务")
    ax = fig.add_axes([.04, .09, .92, .72]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    box(ax, (.015, .78, .45, .19), "输入数据与任务要求", "数据集 / 单位 / 时间空间坐标 / 保存精度\n指标定义 / 结果保持要求 / 允许误差")
    box(ax, (.535, .78, .45, .19), "水印算法与实验配置", "算法类型 / 检测功能 / 消息长度 / 辅助数据\n参数选择、阈值校准与测试集评价分开")
    arrow(ax, (.24, .77), (.43, .68)); arrow(ax, (.76, .77), (.57, .68))
    box(ax, (.15, .53, .70, .14), "嵌入水印 → 保持原数据精度保存 → 重新加载", "计算数值误差、检查输入约束；同一份水印数据进入三个评价模块", title_size=17, text_size=12)
    for x in [.17, .50, .83]: arrow(ax, (.50, .52), (x, .43))
    box(ax, (.015, .19, .30, .23), "水印检测与消息提取", "检出率 / 误报率\n消息比特错误率（BER）\n原始数据恢复与辅助数据", text_size=14)
    box(ax, (.35, .19, .30, .23), "科学指标与状态", "连续量 / 事件日期 / 等级\n日尺度 MHW 与 DHW\n变化幅度与数量", text_size=14)
    box(ax, (.685, .19, .30, .23), "固定模型下游任务", "固定 POD / LSTM 重建\n相同测试位置与权重\n输出变化与任务误差", text_size=14)
    for x in [.17, .50, .83]: arrow(ax, (x, .18), (.50, .105))
    box(ax, (.06, .005, .88, .10), "评价结果：满足指定任务要求 / 不满足 / 证据不足", "同时报告实验条件、变化分布、容差敏感性及数据和代码", color=ORANGE, title_size=18, text_size=12)
    fig.text(.045, .035, "实际用途的允许误差尚未确定时，报告研究设定下的结果和连续变化量，并说明结论范围。", fontsize=12, color=MUTED)
    save(fig, "F0_evaluation_framework")


def mechanisms():
    fig = canvas("研究点二：用对照实验解释变化发生在哪一步",
                 "从输入扰动到指标计算和模型输出，以对照实验检验解释")
    ax = fig.add_axes([.04, .10, .92, .72]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    steps = [("数值修改", "幅度 / 数量\n位置 / 时间"), ("科学计算", "连续统计 / 阈值\n事件规则 / 累积窗口"),
             ("科学结果", "日期 / 等级 / 强度\n重建输出 / 任务误差"), ("用途判断", "指定要求是否满足\n影响大小与适用条件")]
    for i, (title, body) in enumerate(steps):
        x = .012 + i * .25
        box(ax, (x, .62, .225, .25), title, body, text_size=15)
        if i < 3: arrow(ax, (x + .232, .745), (x + .248, .745))
    ax.text(.5, .49, "三类已有对照：改变一个因素，同时记录其他条件及水印检测结果", ha="center", fontsize=18, weight="bold")
    controls = [("阈值恢复", "恢复跨阈值的修改\n检查事件日期是否恢复\n强度是否仍有差异"),
                ("时间位置对照", "保持扰动分布与数量\n移动扰动发生日期\n检查窗口累积与事件变化"),
                ("固定模型对照", "固定缺测位置、模型与参照\n比较水印前后的重建结果\n区分输出变化与任务误差")]
    for i, (title, body) in enumerate(controls):
        box(ax, (.015 + i * .335, .08, .30, .29), title, body, color=ORANGE, text_size=14)
    fig.text(.045, .075, "保留改变与未改变的结果；机制对照单独标记。时间移动后检测失败的结果，不作为新的成功水印方法。", fontsize=13)
    fig.text(.045, .035, "研究对象是计算结果的改变及其条件；实际生态损害和业务接受程度需要相应的额外证据。", fontsize=12, color=MUTED)
    save(fig, "F4_mechanism_analysis")


def reconstruction():
    from build_meeting_reconstruction_case_20261022 import build
    evidence = build()
    with (OUT / "reconstruction_before_after.csv").open() as f:
        rows = list(csv.DictReader(f))
    dates = np.array([r["date"] for r in rows], dtype="datetime64[D]")
    values = lambda key: np.array([float(r[key]) for r in rows])
    m = evidence["metrics"]
    fig = canvas("海温重建：加水印前后，重建精度改变了多少？",
                 "GAHSW · 2022 年全部 52 周 · 同一固定 POD · 同时隐藏 Niño3.4 区域的 500 个格点")
    fig.text(.085, .81, "① 区域平均海温：原始参照与两份重建结果", fontsize=17, weight="bold")
    ax = fig.add_axes([.085, .49, .52, .265])
    for key, label, color, style, width in [
            ("reference_mean_C", "原始海温参照", INK, "-", 1.8),
            ("before_mean_C", "加水印前重建", BLUE, "-", 3),
            ("after_mean_C", "加水印后重建", ORANGE, "--", 1.8)]:
        ax.plot(dates, values(key), label=label, color=color, linestyle=style, linewidth=width)
    ax.set_ylim(25, 27.5); ax.set_yticks(np.arange(25, 27.6, .5))
    ax.set_ylabel("Temperature（℃）", fontsize=12)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3, fontsize=11.5, frameon=False, borderaxespad=0)
    ax.text(.025, .10, "蓝、橙两条重建曲线几乎重合", transform=ax.transAxes, fontsize=12, color=MUTED,
            bbox=dict(facecolor="white", alpha=.85, edgecolor="none", pad=4))
    ax2 = fig.add_axes([.085, .195, .52, .17])
    fig.text(.085, .413, "② 逐周 RMSE 变化：加水印后 − 加水印前", fontsize=17, weight="bold")
    ax2.plot(dates, values("RMSE_change_C")*1e5, color=ORANGE, linewidth=1.7)
    ax2.axhline(0, color=MUTED, linestyle="--", linewidth=1)
    ax2.set_ylim(-1, 2); ax2.set_yticks([-1, 0, 1, 2])
    ax2.set_ylabel(r"ΔRMSE（$10^{-5}$ ℃）", fontsize=12)
    ax2.set_xlabel("Time（2022）", fontsize=12)
    for a in [ax, ax2]:
        a.set_xlim(dates[0], dates[-1]); a.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        a.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        a.spines[["top", "right"]].set_visible(False); a.grid(alpha=.15)
        a.tick_params(labelsize=11)
    panel = fig.add_axes([.66, .20, .30, .61]); panel.axis("off")
    panel.text(.5, .94, "相同输入位置 · 相同模型 · 相同参照", ha="center", fontsize=14, color=BLUE, weight="bold")
    panel.text(.5, .87, "500 个隐藏格点 × 52 周 = 26,000 个温度值", ha="center", fontsize=12, color=MUTED)
    panel.text(.5, .73, "全年全部隐藏值的 RMSE", ha="center", fontsize=18, weight="bold")
    for y, label, key, color in [(.60, "加水印前", "original_RMSE_C", BLUE), (.39, "加水印后", "candidate_RMSE_C", ORANGE)]:
        panel.text(.5, y, label, ha="center", fontsize=14, color=color)
        panel.text(.5, y-.095, f"{m[key]:.6f} ℃", ha="center", fontsize=28, weight="bold", color=color)
    panel.text(.5, .15, f"变化：+{m['task_RMSE_change_C']:.9f} ℃", ha="center", fontsize=15, color=ORANGE, weight="bold")
    panel.text(.5, .03, f"两份输出之间的 RMS：{m['output_RMS_C']:.9f} ℃", ha="center", fontsize=12, color=MUTED)
    fig.text(.045, .105, "本例：水印通过检测与输入约束；原有重建误差约 0.45℃，加水印后的 RMSE 增量约 0.00000177℃。", fontsize=13)
    fig.text(.045, .063, "评价思路：Beckers 等（2006）§3，隐藏已知值后计算重建误差；本项目使用固定 POD，不是完整 DINEOF 复现。", fontsize=11, color=MUTED)
    fig.text(.045, .027, "上图为区域均值；RMSE 对全部隐藏值计算。参照为原始 OISST 产品；单例影响很小不等于证明所有用途可用。", fontsize=11, color=MUTED)
    save(fig, "F5_fixed_reconstruction")
    return evidence


def definitions():
    """Recompute displayed climate constants from the existing reference arrays."""
    from datetime import date
    source = ROOT / "results/rp1_daily_mhw_dhw_v1"
    dates = np.load(source / "dates.npy").astype(str)
    info = json.loads((source / "extraction.json").read_text())
    x = np.load(source / "original_packed.npy", mmap_mode="r")[:, [598, 650]].astype(float)
    x = x * info["scale_factor"] + info["add_offset"]
    years = np.array([int(d[:4]) for d in dates])
    months = np.array([int(d[5:7]) for d in dates])
    days = np.array([(date(2012, int(d[5:7]), int(d[8:10])) - date(2012, 1, 1)).days for d in dates])
    q = np.empty(366); means = np.empty(366); counts = np.zeros(366, int)
    for day in range(366):
        if day == 59:
            continue
        centers = np.flatnonzero((years >= 1982) & (years <= 2011) & (days == day))
        assert len(centers) == 30
        ix = (centers[:, None] + np.arange(-5, 6)).ravel()
        ix = ix[(ix >= 0) & (ix < len(x))]
        values = np.sort(x[ix, 0]); h = .9 * (len(values) - 1); j = int(np.floor(h)); f = h - j
        q[day] = values[j] * (1 - f) + values[min(j + 1, len(values) - 1)] * f
        means[day] = values.mean(); counts[day] = len(values)
    q[59] = (q[58] + q[60]) / 2; means[59] = (means[58] + means[60]) / 2
    smooth = np.array([q[(day + np.arange(-15, 16)) % 366].mean() for day in range(366)])
    seasonal = np.array([means[(day + np.arange(-15, 16)) % 366].mean() for day in range(366)])
    saved = np.load(source / "mhw_climatology.npz")
    np.testing.assert_allclose(smooth, saved["threshold"][:, 598], rtol=0, atol=1e-12)
    np.testing.assert_allclose(seasonal, saved["seasonal"][:, 598], rtol=0, atol=1e-12)
    assert counts[1] == 326
    climate_years = np.arange(1985, 2013)
    monthly = np.array([[x[(years == year) & (months == month), 1].mean()
                         for month in range(1, 13)] for year in climate_years])
    centered = climate_years - climate_years.mean()
    slopes = (centered[:, None] * monthly).sum(axis=0) / (centered @ centered)
    adjusted = monthly.mean(axis=0) + (1988.285714285714 - climate_years.mean()) * slopes
    mmm = float(adjusted.max())
    np.testing.assert_allclose(mmm, np.load(source / "dhw_climatology.npz")["mmm"][650], rtol=0, atol=1e-12)
    restorations = []
    for year in [2024, 2025]:
        with (ROOT / f"results/rp1_boundary_validation_v14/runs/daily_{year}/metrics.csv").open() as f:
            rows_ = list(csv.DictReader(f))
        for point in ["nshgw_0", "sdhsw_0", "hgw_0"]:
            selected = [r for r in rows_ if r["point"] == point]
            assert len(selected) == 30 and all(r["restoration_exact"] == "True" for r in selected)
            restorations.append({"dataset": f"daily_{year}", "point": point, "restoration_exact": 30, "total": 30})
    with (OUT / "mhw_threshold_steps.csv").open("w") as f:
        writer = csv.writer(f); writer.writerow(["calendar_day", "sample_count", "raw_q90_C", "smoothed_threshold_C"])
        for day in range(366):
            writer.writerow([str(np.datetime64("2012-01-01") + np.timedelta64(day, "D"))[5:], counts[day] if day != 59 else "interpolated", q[day], smooth[day]])
    audit = {"mhw_cell": 598, "mhw_reference_center_years": [1982, 2011], "jan02_samples": int(counts[1]),
             "jan02_raw_q90_C": float(q[1]), "jan02_threshold_C": float(smooth[1]), "jan02_seasonal_mean_C": float(seasonal[1]),
             "reference_edge": "Four preceding dates in 1981 are unavailable for the 1982-01-02 center; excluded, not padded.",
             "mhw_recomputed_calendar_days": 366, "dhw_cell": 650, "mmm_C": mmm, "restoration_results": restorations,
             "source_sha256": {str((source / name).relative_to(ROOT)): hashlib.sha256((source / name).read_bytes()).hexdigest()
                               for name in ["dates.npy", "original_packed.npy", "extraction.json", "mhw_climatology.npz", "dhw_climatology.npz"]}}
    (OUT / "definition_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    fig = canvas("MHW 当天阈值怎样算？先求历史分位数，再按日历日平滑",
                 "案例：南纬 17.625°、东经 146.625° · 1982—2011 年气候参考期 · 1 月 2 日")
    ax = fig.add_axes([.04, .13, .92, .67]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    items = [("① 历史样本", "每年目标日前后各 5 天\n合并参考期各年的样本"),
             ("② 分位数", "对每个日历日分别计算\n第 90 百分位数 q(d)"),
             ("③ 平滑", "取前后各 15 个日历日\n共 31 个 q(d) 的均值"),
             ("④ 事件识别", "SST 严格大于当天阈值\n再检查连续天数与间隔")]
    for i, (title, body) in enumerate(items):
        left = .012 + .25 * i
        box(ax, (left, .61, .225, .31), title, body, title_size=17, text_size=13)
        if i < 3: arrow(ax, (left + .232, .765), (left + .248, .765))
    box(ax, (.045, .08, .40, .35), "1 月 2 日的未平滑分位数", f"326 个可用历史样本\nq(1月2日) = {q[1]:.6f} ℃", text_size=18)
    box(ax, (.555, .08, .40, .35), "1 月 2 日最终判定阈值", f"12月18日—1月17日的 31 个 q 均值\n阈值 = {smooth[1]:.6f} ℃", color=ORANGE, text_size=17)
    arrow(ax, (.46, .26), (.54, .26))
    fig.text(.045, .105, "年末与年初按日历循环平滑；同一组历史阈值用于原始数据和水印数据，不用测试年度重新计算。", fontsize=13)
    fig.text(.045, .058, "样本通常为 30×11=330 个；此例参考序列起点缺少 1981 年末 4 天，实际使用 326 个。", fontsize=12, color=MUTED)
    save(fig, "F6_mhw_threshold_computation")
    return audit


def mhw_temperature_comparison():
    """Draw actual SST before/after embedding with unchanged climate references."""
    from datetime import date
    source = ROOT / "reports/rp1_paper_evidence_v18/cases/full_context_timelines.csv"
    with source.open() as f:
        full = [r for r in csv.DictReader(f) if r["cell"] == "598"]
    selected = [r for r in full if "2023-12-28" <= r["date"] <= "2024-01-14"]
    dates = np.array([r["date"] for r in selected], dtype="datetime64[D]")
    t = mdates.date2num(dates)
    doy = [(date(2012, int(r["date"][5:7]), int(r["date"][8:10])) - date(2012, 1, 1)).days for r in selected]
    reference = ROOT / "results/rp1_daily_mhw_dhw_v1/mhw_climatology.npz"
    climate = np.load(reference)
    mu = climate["seasonal"][doy, 598]
    threshold = np.array([float(r["MHW_threshold_C"]) for r in selected])
    np.testing.assert_allclose(threshold, climate["threshold"][doy, 598], rtol=0, atol=1e-12)
    values = {name: np.array([float(r[name + "_SST_C"]) for r in selected]) for name in ["original", "marked"]}
    members = {name: np.array([float(r[name + "_member"]) == 1 for r in selected]) for name in values}
    # Check that the plotted event is precisely the event already audited in the report.
    assert list(dates[members["original"]].astype(str)) == [f"2024-01-{d:02d}" for d in range(3, 12)]
    assert list(dates[members["marked"]].astype(str)) == [f"2024-01-{d:02d}" for d in range(2, 12)]
    jan2 = next(i for i, r in enumerate(selected) if r["date"] == "2024-01-02")
    assert values["original"][jan2] < threshold[jan2] < values["marked"][jan2]
    assert np.max(np.abs(values["marked"] - values["original"])) < .010000001
    teal = "#4B7B61"
    fig = canvas("MHW：水印前后的海温曲线与事件识别",
                 "HGW · 2023-12-28—2024-01-14 · 南纬17.625°，东经146.625° · 气候参考及主图坐标范围相同")
    limits = (float(mu.min() - .12), float(values["marked"].max() + .14))
    for name, pos, color, title in [
            ("original", [.075, .45, .395, .33], BLUE, "水印前：1月3—11日，9天"),
            ("marked", [.555, .45, .395, .33], ORANGE, "水印后：1月2—11日，10天")]:
        ax = fig.add_axes(pos); ax.set_facecolor("white")
        ax.plot(t, values[name], color=color, lw=2, marker="o", ms=3.4, label="海温 SST")
        ax.plot(t, threshold, color=teal, lw=1.8, ls="--", label="MHW判定阈值")
        ax.plot(t, mu, color=MUTED, lw=1.5, ls=":", label="历史气候均值")
        ax.fill_between(t, mu, values[name], where=members[name], color=color, alpha=.14)
        begin = t[np.flatnonzero(members[name])[0]]
        ax.axvline(begin, color=color, lw=1, ls=":", alpha=.6)
        ax.scatter(t[jan2], values[name][jan2], s=60, facecolor="white", edgecolor=color, linewidth=1.7, zorder=5)
        ax.set_xlim(t[0], t[-1]); ax.set_ylim(limits)
        ax.set_title(title, fontsize=16, loc="left", pad=10)
        ax.set_xlabel("Time", fontsize=12); ax.set_ylabel("Temperature (°C)", fontsize=12)
        ax.set_xticks(mdates.date2num(np.array(["2023-12-28", "2024-01-01", "2024-01-05", "2024-01-09", "2024-01-13"], dtype="datetime64[D]")))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d")); ax.tick_params(labelsize=11)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=.13)
        if name == "original":
            ax.legend(loc="lower right", fontsize=10, frameon=False, ncol=1)
    zoom = fig.add_axes([.075, .155, .395, .18]); zoom.set_facecolor("white")
    ix = np.array(["2024-01-01" <= r["date"] <= "2024-01-03" for r in selected])
    for name, color, marker in [("original", BLUE, "o"), ("marked", ORANGE, "s")]:
        zoom.plot(t[ix], values[name][ix], color=color, lw=1.6, marker=marker, ms=5, label="水印前" if name == "original" else "水印后")
    zoom.plot(t[ix], threshold[ix], color=teal, ls="--", lw=1.8, label="阈值")
    zoom.set_xlim(t[ix][0] - .08, t[ix][-1] + .08); zoom.set_ylim(29.47, 29.76)
    zoom.set_xticks(t[ix]); zoom.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    zoom.set_yticks([29.50, 29.60, 29.70]); zoom.tick_params(labelsize=11)
    zoom.set_title("局部放大：1月1—3日，查看阈值附近的差异", fontsize=13, loc="left", pad=9)
    zoom.set_xlabel("Time", fontsize=12); zoom.set_ylabel("Temperature (°C)", fontsize=12)
    zoom.spines[["top", "right"]].set_visible(False); zoom.grid(axis="y", alpha=.13)
    zoom.legend(loc="upper left", ncol=3, fontsize=10, frameon=False)
    fig.text(.555, .325, "1月2日：只改变约0.01℃，但越过了当天阈值", fontsize=15, weight="bold")
    for y, label, v, color in [(.275, "水印前", values["original"][jan2], BLUE),
                              (.233, "判定阈值", threshold[jan2], teal),
                              (.191, "水印后", values["marked"][jan2], ORANGE)]:
        fig.text(.57, y, f"{label}：{v:.6f} ℃", fontsize=17, color=color)
    fig.text(.555, .142, "结合之后连续超阈值的日期，事件开始日提前1天。", fontsize=12, color=MUTED)
    fig.text(.045, .063, "浅色区域仅标出完整规则识别的事件及其相对气候均值的强度；12月30日虽超阈值，但未持续5天。", fontsize=12)
    fig.text(.045, .028, "圆点/方点为真实逐日值，连线仅帮助阅读；主图曲线差异很小，局部图未放大扰动数值，也未重新判定事件。", fontsize=11, color=MUTED)
    save(fig, "F7_mhw_temperature_comparison")
    with (OUT / "mhw_temperature_comparison.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "original_SST_C", "marked_SST_C", "MHW_threshold_C", "climate_mean_C", "original_member", "marked_member"])
        for i, r in enumerate(selected):
            writer.writerow([r["date"], values["original"][i], values["marked"][i], threshold[i], mu[i], int(members["original"][i]), int(members["marked"][i])])
    return {"cell": 598, "plot_start": str(dates[0]), "plot_end": str(dates[-1]), "plotted_days": len(selected),
            "original_event_days": 9, "marked_event_days": 10, "same_main_axes": True, "climate_reference_unchanged": True,
            "jan02_original_C": float(values["original"][jan2]), "jan02_marked_C": float(values["marked"][jan2]),
            "jan02_threshold_C": float(threshold[jan2]),
            "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [source, reference]}}


def inline(text):
    text = html.escape(text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", lambda m: '<a href="' + html.escape(html.unescape(m[2]), quote=True) + '">' + m[1] + '</a>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    return text


def render_report():
    scope = json.loads((ROOT / "configs/rp1/rp1_current_baseline_scope.json").read_text())
    assert len(scope["active_methods"]) == 25
    assert len(scope["experimental_remaining3_v23"]) == 3
    report_text = REPORT.read_text()
    with (ROOT / "reports/rp1_paper_evidence_v18/tables/T2b_repeats.csv").open() as f:
        for r in csv.DictReader(f):
            expected = "| " + " | ".join([r["display_method"], r["dataset"][-4:], r["gate"] + "/30",
                                           r["MHW_joint"] + "/30", r["MHW_category_joint"] + "/30", r["DHW48_joint"] + "/30"]) + " |"
            assert expected in report_text, expected
    lines = REPORT.read_text().splitlines(); blocks = []; i = 0; headings = []
    while i < len(lines):
        line = lines[i].strip()
        if not line: i += 1; continue
        if line.startswith("```"):
            code = []; i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i]); i += 1
            assert i < len(lines), "Unclosed code block"
            blocks.append('<pre><code>' + html.escape('\n'.join(code)) + '</code></pre>'); i += 1; continue
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#")); title = line[level:].strip(); anchor = f"section-{len(headings)}"
            headings.append((level, title, anchor)); blocks.append(f'<h{level} id="{anchor}">{inline(title)}</h{level}>'); i += 1; continue
        image = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", line)
        if image:
            path = (OUT / image[2]).resolve(); assert path.is_file(), path
            data = base64.b64encode(path.read_bytes()).decode()
            blocks.append(f'<figure><img alt="{html.escape(image[1])}" src="data:image/png;base64,{data}"><figcaption>{inline(image[1])}</figcaption></figure>'); i += 1; continue
        if line.startswith("|"):
            group = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [s.strip() for s in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", s) for s in cells): group.append(cells)
                i += 1
            table = '<div class="table-wrap"><table><thead><tr>' + ''.join('<th>' + inline(c) + '</th>' for c in group[0]) + '</tr></thead><tbody>'
            table += ''.join('<tr>' + ''.join('<td>' + inline(c) + '</td>' for c in row) + '</tr>' for row in group[1:])
            blocks.append(table + '</tbody></table></div>'); continue
        if line.startswith("> "):
            blocks.append('<blockquote>' + inline(line[2:]) + '</blockquote>'); i += 1; continue
        if line.startswith("- "):
            items = []
            while i < len(lines) and lines[i].strip().startswith("- "):
                items.append('<li>' + inline(lines[i].strip()[2:]) + '</li>'); i += 1
            blocks.append('<ul>' + ''.join(items) + '</ul>'); continue
        paragraph = [line]; i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "|", "- ", "> ", "![", "```")):
            paragraph.append(lines[i].strip()); i += 1
        blocks.append('<p>' + inline(' '.join(paragraph)) + '</p>')
    nav = ''.join(f'<a href="#{a}">{html.escape(t)}</a>' for level, t, a in headings if level == 2)
    css = '''*{box-sizing:border-box}body{margin:0;background:#edf2f6;color:#183347;font:17px/1.85 "Noto Sans SC","Microsoft YaHei","PingFang SC",sans-serif}main{max-width:1100px;margin:30px auto;background:white;padding:48px 64px;box-shadow:0 6px 30px #17334712}h1{font-size:32px;line-height:1.4;margin:0 0 20px}h2{font-size:25px;margin:48px 0 20px;padding-top:12px;border-top:2px solid #d7e2e9;break-after:avoid}h3{font-size:19px;margin:28px 0 10px;break-after:avoid}p{margin:14px 0}a{color:#17668d;text-decoration:none}a:hover{text-decoration:underline}strong{color:#103b56}blockquote{margin:22px 0;padding:16px 22px;border-left:4px solid #17668d;background:#edf5fa;font-size:19px}nav{display:grid;grid-template-columns:1fr 1fr;gap:7px 22px;background:#f5f8fb;padding:22px;margin-bottom:30px;font-size:15px}figure{margin:24px 0;break-inside:avoid}img{width:100%;height:auto}figcaption{font-size:14px;color:#567083;margin:8px 0}.table-wrap{overflow:auto;margin:20px 0}table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.65}th,td{border:1px solid #d7e2e9;padding:10px 12px;text-align:left;vertical-align:top}th{background:#eaf1f6;font-weight:600}tr:nth-child(even) td{background:#f8fafc}code{background:#eef2f5;padding:2px 5px;font-size:.9em}li{margin:7px 0}.print{position:fixed;right:24px;bottom:22px;border:0;border-radius:8px;background:#17668d;color:white;padding:12px 20px;font-size:15px;cursor:pointer}@media(max-width:800px){main{margin:0;padding:25px 18px}nav{grid-template-columns:1fr}h1{font-size:27px}h2{font-size:22px}}@media print{@page{size:A4;margin:16mm 15mm}body{background:white;font-size:10.5pt;line-height:1.65}main{padding:0;margin:0;box-shadow:none;max-width:none}nav,.print{display:none}h1{font-size:22pt}h2{font-size:17pt;margin-top:22pt}h3{font-size:12pt}table{font-size:9pt}th,td{padding:6px}tr{break-inside:avoid}thead{display:table-header-group}a{color:inherit}figure{margin:14px 0}figcaption{font-size:9pt}}'''
    css += 'pre{background:#f2f6f9;border-left:3px solid #17668d;padding:16px 20px;overflow:auto;line-height:1.8;white-space:pre-wrap;break-inside:avoid}pre code{padding:0;background:none;font-family:Consolas,"Noto Sans SC",monospace}'
    document = '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RP1 组会汇报报告 2026年10月22日</title><style>' + css + '</style></head><body><main>' + blocks[0] + '<nav>' + nav + '</nav>' + ''.join(blocks[1:]) + '</main><button class="print" onclick="window.print()">打印 / 保存 PDF</button></body></html>'
    path = OUT / "RP1_组会汇报报告_20261022.html"; path.write_text(document)
    assert len([h for h in headings if h[0] == 2 and re.match(r"[一二三四五六七八九十]+、", h[1])]) == 9
    assert document.count('<figure>') == 8
    assert len(re.findall(r"^\| [NSG]\d{2} \|", report_text, re.M)) == 33
    with (ROOT / "results/rp1_remaining3_full_tasks_v23/literature33_status.csv").open() as f:
        source_ids = {r["id"] for r in csv.DictReader(f)}
    assert set(re.findall(r"^\| ([NSG]\d{2}) \|", report_text, re.M)) == source_ids
    for removed in ["上周建议与研究调整", "方法覆盖与公平比较", "评价范围与身份", "适配", "宿主", "成品", "回读", "登记检查"]:
        assert removed not in report_text, removed
    # Check all local Markdown evidence links before delivery.
    for target in re.findall(r"\]\(([^)]+)\)", REPORT.read_text()):
        if not target.startswith(("https://", "http://", "#")):
            assert (OUT / target).resolve().exists(), target
    return path


if __name__ == "__main__":
    setup_fonts(); framework(); mechanisms(); pod = reconstruction(); definition_audit = definitions()
    temperature_case = mhw_temperature_comparison()
    path = render_report()
    sources = [ROOT / "configs/rp1/rp1_current_baseline_scope.json", ROOT / "results/rp1_remaining3_full_tasks_v23/summary.json",
               OUT / "reconstruction_before_after.csv", OUT / "reconstruction_before_after_audit.json",
               ROOT / "reports/rp1_paper_evidence_v18/tables/T2b_repeats.csv", ROOT / "reports/rp1_paper_evidence_v18/cases/full_context_events.json",
               ROOT / "results/rp1_remaining3_full_tasks_v23/literature33_status.csv", OUT / "definition_audit.json", OUT / "audit.json", REPORT, Path(__file__)]
    audit = {"report_sections": 9, "embedded_figures": 8, "methods_introduced": 33, "local_links_checked": True, "new_experiments": 0,
             "pod_case": pod, "definitions": definition_audit, "mhw_temperature_case": temperature_case,
             "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    (OUT / "report_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"html": str(path), "markdown": str(REPORT), "figures": 8, "sections": 9}, ensure_ascii=False))
