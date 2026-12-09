"""Static browsable reports, using source-defined groups and denominators."""

from __future__ import annotations

import csv
import html
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

from .common import CatalogError, atomic_json, canonical, digest, read_json, sha256
from .evidence import historical_counts, iter_records


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def comparison_rows(store: Path, *, branch: str, method=None) -> list[dict]:
    if branch == "generative":
        return [r["raw"] for r in iter_records(store, batch="v16", method=method,
                                              table="use_comparison.csv")]
    if branch == "zero_watermark":
        return [r["raw"] for r in iter_records(store, batch="tin_v14", method=method,
                                              table="summary.csv")]
    if branch != "observational":
        raise CatalogError(f"unknown_comparison_branch: {branch}")
    # v14 already contains v13. Never concatenate both versions of the table.
    batch = "v14" if (store / "batches/v14/manifest.json").exists() else "v13"
    groups = defaultdict(list)
    fields = ("batch", "dataset", "method", "point", "task", "comparison_group",
              "information_bits", "requirement")
    for record in iter_records(store, batch=batch, method=method, table="purpose_comparison.csv"):
        raw = dict(record["raw"])
        raw.setdefault("batch", batch)
        groups[tuple(raw.get(k, "") for k in fields)].append(record)
    output = []
    for key, rows in sorted(groups.items()):
        identities = [r["experiment_id"] for r in rows]
        if None in identities or len(set(identities)) != len(identities):
            raise CatalogError(f"ambiguous_group_denominator: {key}")
        raw_rows = [r["raw"] for r in rows]
        costs = sorted({r.get("side_bytes", "") for r in raw_rows})
        output.append({
            **dict(zip(fields, key)), "historical_artifact_references": len(rows),
            "source_joint_met": sum(r.get("joint_requirement_met") == "True" for r in raw_rows),
            "source_joint_false": sum(r.get("joint_requirement_met") == "False" for r in raw_rows),
            "known_failure_rows": sum(
                r["requirement_status"] == "not_met" or r["raw"].get("detected") == "False"
                or r["raw"].get("constraint_status") == "not_met" for r in rows),
            "insufficient_evidence_rows": sum(
                r["requirement_status"] == "insufficient_evidence"
                or "insufficient" in r["raw"].get("constraint_status", "") for r in rows),
            "source_joint_not_evaluated": sum(
                r.get("joint_requirement_met", "") == "" for r in raw_rows),
            "side_bytes_values": "|".join(costs),
            "business_status": "not_evaluated",
            "denominator_scope": "this dataset/configuration/batch/task only; not pooled",
        })
    return output


def build_report(root: Path, store: Path, registry: dict) -> dict:
    manifests = {p.parent.name: sha256(p) for p in sorted((store / "batches").glob("*/manifest.json"))}
    fingerprint = digest(canonical({"registry": registry["registry_sha256"],
                                    "imports": manifests, "report_version": 2}))
    destination = store / "reports" / fingerprint[:16]
    if destination.exists():
        expected = read_json(destination / "files.json")
        if any(not (destination / name).is_file() or sha256(destination / name) != value
               for name, value in expected.items()):
            raise CatalogError("report_output_changed; refusing overwrite")
        return {"status": "unchanged", "report": str(destination / "index.html")}
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".report-", dir=destination.parent))
    links = []

    def link(path: Path, label: str) -> str:
        if not path.exists():
            raise CatalogError(f"missing_report_target: {path}")
        href = quote(os.path.relpath(path, destination), safe="/.")
        links.append(str(path.resolve()))
        return f'<a href="{href}">{html.escape(label)}</a>'

    def table(rows, columns):
        heading = "".join(f"<th>{html.escape(label)}</th>" for _, label in columns)
        body = "".join("<tr>" + "".join(
            f"<td>{html.escape(str(row.get(key, '')))}</td>" for key, _ in columns
        ) + "</tr>" for row in rows)
        return f'<div class="scroll"><table><thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table></div>'

    counts = historical_counts(store)
    obs = comparison_rows(store, branch="observational")
    gen = comparison_rows(store, branch="generative")
    tin = comparison_rows(store, branch="zero_watermark")
    coverage = defaultdict(set)
    imported_rows = Counter()
    for batch in manifests:
        for entry in iter_records(store, batch=batch):
            if entry["method"]:
                coverage[entry["method"]].add(batch)
                imported_rows[entry["method"]] += 1
    capabilities = []
    for method in registry["methods"]:
        caps = method["configuration_capabilities"]
        capabilities.append({
            "literature_id": method["literature_id"], "method": method["id"],
            "branch": method["branch"], "research_status": method["implementation_status"],
            "imported_batches": ", ".join(sorted(coverage[method["id"]])),
            "historical_configuration_records": len(caps),
            "function_by_source": "; ".join(sorted({
                r.get("message_mode", r.get("function", "")) for r in caps})),
            "Original_or_equivalent": "; ".join(sorted({
                f"Original={r.get('Original_required', r.get('needs_original_evaluation_data', '?'))},"
                f"equivalent={r.get('Original_equivalent_side', '?')}" for r in caps})),
            "system_execution": "not_implemented", "business_status": "not_evaluated",
            "gap": "; ".join(method["gaps"]),
        })
    write_csv(stage / "capabilities.csv", capabilities)
    write_csv(stage / "observational_use.csv", obs)
    write_csv(stage / "generative_use.csv", gen)
    write_csv(stage / "zero_watermark.csv", tin)
    # Illustrative cases are references to existing rows, never new trials.
    cases = {}
    for entry in iter_records(store, batch="v14", table="purpose_comparison.csv"):
        raw = entry["raw"]
        category = ("insufficient_evidence" if "insufficient" in raw.get("constraint_status", "")
                    else "detection_failure" if raw.get("detected") == "False"
                    else "preserved" if raw.get("joint_requirement_met") == "True"
                    else "changed_or_other_requirement_failed")
        cases.setdefault(category, {
            "category": category, "method": raw["method"], "dataset": raw["dataset"],
            "task": raw["task"], "artifact_path": raw["artifact_path"],
            "source_file": entry["source_file"], "source_row": entry["source_row"],
            "raw": raw, "selection": "first source row; explanatory, not independent validation",
        })
    atomic_json(stage / "cases.json", list(cases.values()))
    atomic_json(stage / "summary.json", {
        "method_counts": registry["method_counts"], "historical_counts": counts,
        "imported_rows_by_method": dict(imported_rows), "business_status": "not_evaluated",
        "stage": "S0/S1", "stage_A_acceptance": "pending_S2_S3_replay_and_full_cases",
        "source_verification": "bytes and recorded identities; no native payload/science replay",
    })
    source_links = []
    for batch in manifests:
        manifest = read_json(store / "batches" / batch / "manifest.json")
        source_links.append(link(store / "batches" / batch / "manifest.json", f"{batch} 来源与哈希"))
        for source in manifest["sources"]:
            if source["path"].endswith("/report.md"):
                source_links.append(link(root / source["path"], f"{batch} 原报告"))

    # CSV links point at the final directory; files exist in stage until publish.
    downloads = " · ".join(f'<a href="{name}">{label}</a>' for name, label in [
        ("capabilities.csv", "33项能力表"), ("observational_use.csv", "观测用途表"),
        ("generative_use.csv", "生成用途表"), ("zero_watermark.csv", "TIN边界"),
        ("cases.json", "案例来源"), ("summary.json", "结构化摘要")])
    content = [
        "<h1>科学数据水印系统：首份证据目录</h1>",
        "<p>S0/S1 · 历史证据导入 · 原始协议保留</p>",
        "<p>已登记23项观测方法、4项生成方法、1项零水印、5项待机制证据候选。"
        "当前支持查询、来源校验和分组报告；复算、嵌入、独立检测及新输入适配尚未接入。</p>",
        f"<p>去重后的历史引用：观测 {counts['observational_draw_references']} 份；"
        f"生成 {counts['generative_pair_references']} 对。本次新增实验：0。"
        "这些是成品引用数，不是可合并的统计样本量。</p>",
        "<p>v14保留v13成品；v16关联v15成品。TimeWak四地点共享一表，"
        "TableMark两身份库共享成品。记录条数、地点数、用途数均不增加独立分母。</p>",
        "<p><strong>业务用途：未评价。</strong>以下要求来自已登记研究情景，"
        "不能把工程校验通过或浮点误差容限当作科学适用性依据。"
        "本次只核对源文件字节和跨文档身份，未重新读取全部原生数组或重算指标。</p>",
        "<p>" + downloads + "</p>",
        "<h2>全方法覆盖与能力</h2>",
        table(capabilities, [("literature_id", "文献ID"), ("method", "方法"),
                             ("branch", "分支"), ("imported_batches", "已导入批次"),
                             ("function_by_source", "历史功能"),
                             ("Original_or_equivalent", "Original依赖"),
                             ("system_execution", "系统执行")]),
        "<h2>观测用途：保持原批次、输入、配置、功能组和任务</h2>",
        "<p>表内分子沿用原记录 joint_requirement_met；已知失败与证据不足分别保留。"
        "完整CSV含辅助信息成本及原要求，不跨日／周成品拼接，不跨组排名。</p>",
        table(obs, [("batch", "批次"), ("dataset", "输入"), ("method", "方法"),
                    ("point", "配置"), ("task", "任务"), ("comparison_group", "功能组"),
                    ("information_bits", "信息位"), ("source_joint_met", "原联合满足数"),
                    ("historical_artifact_references", "本组分母"),
                    ("known_failure_rows", "已知失败"),
                    ("insufficient_evidence_rows", "仍有证据缺口"),
                    ("source_joint_not_evaluated", "原联合未判定")]),
        "<h2>生成用途：同成品检测与科学分布</h2>",
        "<p>沿用v16情景：MHW／DHW状态1天、DHW峰值0.1°C·周。DHW仅适用地点2／3。"
        "空白代表未评价／不适用，不填零。零负例接受不代表误认概率为零；"
        "1%证据为原配置条件下的研究目标，不提供多配置同时保证。</p>",
        table(gen, [("method", "方法"), ("site", "地点"), ("setting", "配置"),
                    ("variant", "身份版本"), ("n", "原分母"),
                    ("negative_accepted", "负例接受"),
                    ("MHW_1day_joint_met", "MHW联合"),
                    ("DHW_state_1day_joint_met", "DHW状态联合"),
                    ("DHW_peak_0p1Cweek_joint_met", "DHW峰值联合"),
                    ("configuration_FPR1pct_supported", "配置1%证据")]),
        "<h2>零水印独立边界</h2>",
        table(tin, [(k, k) for k in ("zscale", "kind", "n", "paper_accepted",
                                    "calibrated_accepted", "collisions")]),
        "<h2>保持、改变、检测失败与证据不足案例</h2>",
        table(list(cases.values()), [(k, label) for k, label in [
            ("category", "类型"), ("method", "方法"), ("dataset", "输入"), ("task", "任务"),
            ("source_row", "原表数据行")]]),
        "<p>这里只选择可追溯的既有案例。完整时间窗口及三维同成品复算在S2/S3验收。</p>",
        "<h2>来源与后续</h2><p>" + " · ".join(source_links) + "</p>",
        "<p>下一步：登记输入的日MHW/DHW、周固定模型重建和生成分布复算，"
        "逐项核对冻结结果；实际用途要求待确认，自然生成波动对照仍属研究缺口。</p>",
    ]
    page = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>科学数据水印证据目录</title><style>'
            'body{font:16px/1.65 system-ui,sans-serif;max-width:1400px;margin:40px auto;'
            'padding:0 24px;color:#203040;background:#fafcfd}h1,h2{color:#123d52}'
            'a{color:#075e92}.scroll{overflow:auto;max-height:640px;border:1px solid #ccd7df}'
            'table{border-collapse:collapse;width:100%;font-size:13px;background:white}'
            'th,td{padding:8px;border:1px solid #dbe3e8;text-align:left}'
            'th{position:sticky;top:0;background:#e9f1f5}tr:nth-child(even){background:#f5f8fa}'
            '</style><body>' + "\n".join(content) + "</body></html>")
    (stage / "index.html").write_text(page, encoding="utf-8")
    atomic_json(stage / "link_check.json", {"status": "verified", "local_targets": links})
    atomic_json(stage / "files.json", {p.name: sha256(p) for p in sorted(stage.iterdir())})
    stage.rename(destination)
    return {"status": "created", "report": str(destination / "index.html"),
            "summary": counts}
