#!/usr/bin/env python3
"""Compile the locked RP1 confirmation summaries into a reviewer-readable table."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "rp1_confirmation_v2"
METHODS = ["AK", "SRP-WM", "ST-Mark", "HGW-OISST-adapted"]


def aggregate(values: list[str]) -> str:
    return "不满足" if "不满足" in values else "证据不足" if "证据不足" in values else "满足"


def detection_from_independent(d: dict, method: str) -> dict | None:
    try:
        return d["methods"][method]
    except (KeyError, TypeError):
        return None


def detection_from_frozen(d: dict, method: str) -> dict:
    m = d["methods"][method]
    cls = m.get("detection_class", "")
    x = m["detection"]
    if cls == "blind_ownership":
        required = ["positive", "original_null", "wrong_key_null"]
        labels = {"positive": "positive", "original_null": "Original_null", "wrong_key_null": "wrong_key"}
    else:
        required = ["positive", "reference_null", "wrong_reference"]
        labels = {"positive": "positive", "reference_null": "reference_null", "wrong_reference": "wrong_reference"}
    rows = {k: x[k] for k in required}
    passed = (rows["positive"]["rate"] >= .95 and
              rows[required[1]]["rate"] <= .05 and
              rows[required[2]]["rate"] <= .05)
    return {"class": cls, "source": "frozen RP1 detection v1.39 (2021/previous confirmation block)",
            "metrics": rows, "status": "满足" if passed else "不满足",
            "labels": labels, "independent_confirmation": False}


def detection_from_partial(d: dict, method: str) -> dict:
    cls = "blind_ownership" if method in ("AK", "SRP-WM") else "semi_blind_reference"
    x = d[method]
    labels = ["positive", "original_null", "wrong_key_null"] if cls == "blind_ownership" else ["positive", "reference_null", "wrong_reference"]
    rows = {}
    for label in labels:
        vals = x.get(label, [])
        accepted = sum(bool(v.get("accepted")) for v in vals)
        rows[label] = {"accepted": accepted, "n": len(vals), "rate": accepted / len(vals) if vals else None}
    passed = (rows["positive"]["rate"] is not None and rows["positive"]["rate"] >= .95 and
              rows[labels[1]]["rate"] <= .05 and rows[labels[2]]["rate"] <= .05)
    return {"class": cls, "source": "independent RP1 confirmation blocks; point-rate gate; exact intervals in detection_records", "metrics": rows,
            "status": "满足" if passed else "不满足", "independent_confirmation": True}


def main() -> None:
    scalar = json.loads((OUT / "independent_scalar_summary.json").read_text())
    sdeim = json.loads((OUT / "sdeim" / "independent_sdeim_summary.json").read_text())
    detection_path = OUT / "detection" / "summary.json"
    partial_path = OUT / "detection" / "detection_records.json"
    frozen = json.loads((ROOT / "results" / "rq1_v1.39" / "summary.json").read_text())
    partial = json.loads(partial_path.read_text()) if partial_path.exists() else None
    independent = json.loads(detection_path.read_text()) if detection_path.exists() else None
    rows = {}
    for method in METHODS:
        key_rows = scalar["methods"][method]
        scientific = {t: aggregate([v[t]["status"] for v in key_rows.values()]) for t in ["T1", "T2", "T3", "T4"]}
        t5 = sdeim["methods"][method]["aggregate_status"]
        det = None
        det_independent = "证据不足"
        if independent and independent.get("methods", {}).get(method, {}).get("detection"):
            raw = independent["methods"][method]
            det = {"class": raw.get("detection_class"), "source": "independent RP1 confirmation blocks",
                   "metrics": raw.get("detection", {}), "status": raw.get("decision", "证据不足"),
                   "independent_confirmation": raw.get("independent_status") != "NOT_RUN"}
            det_independent = det["status"] if det["independent_confirmation"] else "证据不足"
            if raw.get("frozen_reference"):
                det["frozen_reference"] = raw["frozen_reference_results"]
        elif partial and partial.get(method):
            det = detection_from_partial(partial, method)
            det_independent = det["status"]
        else:
            det = detection_from_frozen(frozen, method)
        tasks = {"检测": det["status"], "本轮独立检测": det_independent, **{f"{t}": scientific[t] for t in scientific}, "T5": t5}
        # The registered RP1 total uses prior frozen detection where the
        # independent confirmation was deliberately not run.  The strict
        # same-block view uses the new detection status and exposes HGW as
        # unresolved instead of silently treating the old block as new data.
        overall_tasks = {k: v for k, v in tasks.items() if k != "本轮独立检测"}
        strict_overall = aggregate([det_independent, *scientific.values(), t5])
        rows[method] = {"tasks": tasks, "overall": aggregate(list(overall_tasks.values())), "strict_confirmation_overall": strict_overall,
                        "detection": det, "scientific": scientific,
                        "representative": next(iter(key_rows.values()))}
    any_meet = any(v["overall"] == "满足" for v in rows.values())
    report = {
        "status": "COMPLETE",
        "registry": "configs/rp1/rp1_confirmation_registry_v2.json",
        "scope": {"fit_indices": [0, 1253], "eval_indices": [1253, 1617], "eval_weeks": 364,
                  "dates": scalar["eval_dates"], "complete_seasons": scalar["original_seasons"]["complete_season_count"],
                  "methods": METHODS, "test_access": False},
        "method_rows": rows,
        "overall_rp1_statement": "没有一种方法同时满足全部已锁定要求。" if not any_meet else "未支持‘没有一种方法同时满足全部已锁定要求’：至少一个方法在本锁定范围内满足全部任务。",
        "overall_statement_supported": not any_meet,
        "strict_confirmation_method_statuses": {m: v["strict_confirmation_overall"] for m, v in rows.items()},
        "interpretation": "‘满足’仅表示通过本注册表中的任务门槛和评价支持；不等价于适用于所有OISST版本、所有科学用途或未来数据。",
        "detection_note": "Detection is kept class-specific. Independent detection is available where summary.json exists; otherwise previous frozen RP1 detection is retained as detection evidence and marked non-independent for this block.",
        "artifacts": {
            "registry": "configs/rp1/rp1_confirmation_registry_v2.json",
            "scalar": "results/rp1_confirmation_v2/independent_scalar_summary.json",
            "field_rows": "results/rp1_confirmation_v2/per_artifact_and_block.json",
            "sdeim": "results/rp1_confirmation_v2/sdeim/independent_sdeim_summary.json",
            "sdeim_manifest": "results/rp1_confirmation_v2/sdeim/manifest.json",
            "detection": "results/rp1_confirmation_v2/detection/summary.json" if detection_path.exists() else "results/rq1_v1.39/summary.json (frozen prior evidence)",
            "seasonal_tests": "tests/test_rp1_seasonal_metrics.py"
        }
    }
    (OUT / "RP1_CONFIRMATION_FINAL_TABLE.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    lines = ["# RP1 independent confirmation — final task table", "", "Scope: fit `[0,1253)`, evaluate `[1253,1617)` (364 weekly samples; 2014-01-05 to 2020-12-20); 27 complete seasons; no OISST Test access.", "", "| Method | RP1 detection evidence | This-round independent detection | T1 spatial field | T2 weekly anomaly | T3 warm episode | T4 complete seasons | T5 fixed LSTM-SDEIM | RP1 total | Strict same-block |", "|---|---|---|---|---|---|---|---|---|---|"]
    for m in METHODS:
        t = rows[m]["tasks"]
        lines.append("| " + m + " | " + " | ".join([t["检测"], t["本轮独立检测"], t["T1"], t["T2"], t["T3"], t["T4"], t["T5"], rows[m]["overall"], rows[m]["strict_confirmation_overall"]]) + " |")
    independent_complete = bool(independent and independent.get("status") == "PASS" and all(
        independent.get("methods", {}).get(m, {}).get("independent_status") == "COMPLETE" for m in METHODS
    ))
    if independent_complete:
        evidence_note = "本轮四个方法的独立检测均已完成；连续 T1–T4 结果按注册的 key panel 汇总（ST-Mark 别名折叠），T5 使用 AK/SRP-WM/HGW 各 20 个 key 和 ST-Mark 1 个原生 pair，并使用 10 个固定 Original 随机种子。"
    else:
        evidence_note = "独立检测尚未覆盖全部方法；RP1 total 对缺失方法保留既有冻结检测证据，strict same-block 将缺失项标为证据不足。连续 T1–T4 结果按注册的 key panel 汇总（ST-Mark 别名折叠），T5 使用 AK/SRP-WM/HGW 各 20 个 key 和 ST-Mark 1 个原生 pair，并使用 10 个固定 Original 随机种子。"
    lines += ["", "Overall interpretation: " + report["overall_rp1_statement"], "", evidence_note, "", "Machine-readable details: `results/rp1_confirmation_v2/RP1_CONFIRMATION_FINAL_TABLE.json`."]
    (OUT / "RP1_CONFIRMATION_FINAL_TABLE.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"status": "PASS", "overall_statement_supported": not any_meet, "output": str(OUT / "RP1_CONFIRMATION_FINAL_TABLE.md")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
