"""Create an auditable scope view; never mutate or rerun frozen experiments."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/rp1_scope_literature_v2"
CONFIG = ROOT / "configs/rp1/numerical_scope_v2"
SOURCE = ROOT / "configs/rp1/numerical_scope_v1/method_scope.json"
TABLE = ROOT / "results/rp1_domain_expansion_v5/current_main_table.csv"
EXCLUDED = {
    "TabWak": ("generated_data", "生成表格水印"),
    "MUSE": ("generated_data", "生成候选选样水印"),
    "TableMark": ("generated_data", "合成表格水印"),
    "TimeWak": ("generated_data", "生成序列水印"),
    "WGTD": ("generated_data", "原论文生成表格对象；用户确认后编辑适配也退出"),
    "TAB-DRW": ("generated_data", "原论文合成表格对象；用户确认后编辑适配也退出"),
    "TIN-DEM-zero": ("zero_watermark", "特征登记核验，不直接嵌入数据"),
    "MIC": ("image_watermark", "遥感影像水印"),
    "NearLossless-DWT": ("image_watermark", "遥感影像水印"),
    "Physics-aware": ("image_watermark", "科学场图像表述；用户确认按原论文对象严格排除"),
}
PENDING = {"GADEW", "Biomedical-SVDD"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CONFIG.mkdir(parents=True, exist_ok=True)
    before = {str(p.relative_to(ROOT)): digest(p) for p in (SOURCE, TABLE)}
    original = json.loads(SOURCE.read_text())["methods"]
    with TABLE.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        table = list(reader)
    rows = []
    for method in original:
        name = method["method"]
        excluded = name in EXCLUDED
        group, reason = EXCLUDED.get(name, ("direct_numeric_embedding", method["scope_reason"]))
        rows.append({
            "literature_id": method["literature_id"], "method": name,
            "decision": "exclude" if excluded else "include",
            "scope_group": group, "reason": reason,
            "implementation_status": "historical_only" if excluded else (
                "pending_mechanism_identity" if name in PENDING else "existing_v5_panel"),
            "primary_source": method["primary_source"],
            "paper_title": method["paper_title"],
        })
    eligible = [r for r in rows if r["decision"] == "include"]
    active = {r["method"] for r in eligible if r["implementation_status"] == "existing_v5_panel"}
    retained = [r for r in table if r["method"] in active]
    excluded_table = [r for r in table if r["method"] not in active]
    assert len(rows) == 33 and len(eligible) == 23 and len(active) == 21
    assert len(retained) == 420 and Counter(r["status"] for r in retained) == {"complete": 334, "incompatible": 86}
    assert {str(p.relative_to(ROOT)): digest(p) for p in (SOURCE, TABLE)} == before
    summary = {
        "date": "2026-10-23", "historical_registered_methods": 33,
        "scope_included": 23, "scope_excluded": 10,
        "exclusion_counts": dict(Counter(r["scope_group"] for r in rows if r["decision"] == "exclude")),
        "existing_panel_methods": 21, "pending_identity_methods": sorted(PENDING),
        "datasets": len({r["dataset"] for r in retained}),
        "retained_pair_status": dict(Counter(r["status"] for r in retained)),
        "retained_validation_records": sum(int(r["validation_records"] or 0) for r in retained),
        "removed_from_current_view_pair_status": dict(Counter(r["status"] for r in excluded_table)),
        "source_sha256": before, "source_hashes_unchanged": True,
        "new_embeddings": 0, "new_evaluations": 0,
        "scope": "Scope-filtered historical v5 records; not a newly run uniform batch; literature candidates not included in counts.",
    }
    write_csv(OUT / "historical33_scope.csv", rows, list(rows[0]))
    write_csv(OUT / "retained_v5_main_table.csv", retained, fields)
    write_csv(OUT / "excluded_v5_rows.csv", excluded_table, fields)
    write_json(OUT / "summary.json", summary)
    write_json(CONFIG / "method_scope.json", {
        "schema_version": "numerical-scope-v2", "date": "2026-10-23",
        "authority": "User excludes generated-data, zero and image watermarks; explicitly confirms WGTD, TAB-DRW and Physics-aware excluded by original research object.",
        "preserve_historical_artifacts": True,
        "new_batch_implementation_allowlist": sorted(active),
        "in_scope_identity_pending": sorted(PENDING),
        "excluded_methods": sorted(EXCLUDED),
        "methods": rows,
        "enforcement": "New batches must load this allowlist; frozen historical runners/configurations are not rewritten.",
    })
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
