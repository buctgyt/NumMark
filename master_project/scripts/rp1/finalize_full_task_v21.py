#!/usr/bin/env python3
"""Delivery checks for the declared v21 experiment, linkage and navigation."""
import csv,json,re
from pathlib import Path
from urllib.parse import unquote
import full_task_extension_v21 as v
import compare_full_task_v21 as c
OUT=v.OUT;ROOT=v.g.ROOT
def main():
    v.verify_source()
    a=v.read(OUT/"verification_candidates.json");assert a["status"]=="PASS" and a["native_exact_replays"]==54
    replays=[v.read(OUT/f"verification_reconstruction_{ds}.json") for ds in v.DATASETS]
    assert all(r["status"]=="VERIFIED" and r["arrays"]==72 and r["metrics"]==72 for r in replays)
    assert v.read(OUT/"pod/verification.json")["scores"]==810
    assert v.read(OUT/"input_failure_verification.json")["products"]==54
    tables={n:c.rows(OUT/n) for n in ("all25_trials.csv","all25_reconstruction.csv","all25_common_POD.csv","main25_shared_periods.csv","literature33_status.csv","new2_common_POD_pairs.csv")}
    expected={"all25_trials.csv":871,"all25_reconstruction.csv":1228,"all25_common_POD.csv":2625,
              "main25_shared_periods.csv":25,"literature33_status.csv":33,"new2_common_POD_pairs.csv":162}
    for k,n in expected.items():assert len(tables[k])==n,(k,len(tables[k]))
    scope=v.read(ROOT/"configs/rp1/rp1_current_baseline_scope.json")
    active={r["method"] for r in scope["active_methods"]}
    assert len(active)==25 and active=={r["method"] for r in tables["all25_trials.csv"]}
    assert not scope["daily_adaptation_pilots"]
    unique=set()
    for r in tables["all25_trials.csv"]:
        key=(r["source_batch"],r["dataset"],r["point"],r["repeat"])
        assert key not in unique;unique.add(key)
    source_files=0
    for name in ("all25_trials.csv","all25_reconstruction.csv","all25_common_POD.csv"):
        for r in tables[name]:
            assert (ROOT/r["source_result"]).is_file(),r["source_result"];source_files+=1
    # All per-configuration counts must agree with the source rows.
    cfg=c.rows(OUT/"all25_configuration_comparison.csv")
    for r in cfg:
        rr=[x for x in tables["all25_trials.csv"] if all(x[k]==r[k] for k in ("source_batch","dataset","point"))]
        assert len(rr)==int(r["n"])
        assert sum(c.yes(x["detected"]) for x in rr)==int(r["detected"])
        for b in v.g.BUDGETS:
            assert sum(c.yes(x[b["id"]+"_identity_input_joint"]) for x in rr)==int(r[b["id"]+"_identity_input_joint"])
    # Source reports and parameter files must exist for every candidate.
    for ds in v.DATASETS:
        manifest=v.read(OUT/"data"/ds/"manifest.json")
        assert v.sha(OUT/"data"/ds/"input.npz")==manifest["file_sha256"]
        for p in (OUT/"runs"/ds).glob("*/r*/metadata.json"):
            meta=v.read(p)
            for name,expected_hash in meta["files_sha256"].items():assert v.sha(p.parent/name)==expected_hash
    probe=v.read(OUT/"mechanism_probes.json")
    assert probe["new_baselines"]==0
    assert probe["GADEW_subcomponent"]["exhaustive_signed_roundtrips"]==321602
    audit=v.read(OUT/"mechanism_audit.json")
    assert {e["id"] for e in audit["entries"]}=={"N06","S05","S08"}
    assert all("not_baseline" in e["status"] for e in audit["entries"])
    new_sources=v.read(OUT/"sources/retrieval.json")+v.read(OUT/"sources/followup_retrieval.json")
    for r in new_sources:
        if "path" in r:assert v.sha(ROOT/r["path"])==r["sha256"]
    # Verify links introduced this round; retain unrelated pre-existing link defects.
    nav=v.read(OUT/"navigation_update.json")
    md=[OUT/"report.md",OUT/"main25_shared_periods.md",OUT/"remaining3_mechanism_report.md",OUT/"README.md",
        ROOT/"docs/RP1_Full_Task_Extension_v21.0.md"]
    md += [ROOT/p for p in nav["modified"] if p.endswith(".md")]
    pending={OUT/"delivery_validation.json",OUT/"delivery_manifest.json"}
    link_count=0
    def links(text):return set(re.findall(r"\]\(([^)]+)\)",text))
    for p in md:
        targets=links(p.read_text());before=OUT/"navigation_before"/p.relative_to(ROOT)
        if before.exists():targets-=links(before.read_text())
        for target in targets:
            if target.startswith(("http:","https:","#","mailto:")):continue
            target=unquote(target.split("#")[0]).strip("<>")
            local=Path(target) if target.startswith("/") else p.parent/target
            local=local.resolve()
            assert local.exists() or local in pending,(str(p),target)
            link_count+=1
    output=dict(status="PASS",frozen_protocol_sources_unchanged=True,
        exact_native_embedding_replays=54,positive_detection_replays=54,
        exact_fixed_reconstruction_replays=sum(r["arrays"] for r in replays),
        POD_additional_coefficient_checks=162,new_common_POD_scores=810,
        original_identity_checks=12,source_result_links_checked=source_files,
        current_active_methods=25,literature_entries=33,pending_mechanisms=3,
        new_method_implementations_this_round=0,new_weekly_products=54,reused_daily_products=54,
        new_or_introduced_local_links_checked=link_count,
        conditions="Existing method code unchanged; no new training; grouped outputs include failures; no operational standard claim.",
        negative_control_scope="All registered controls executed for each product; stored detection files hash-checked. Independent replay covers positive detection; no population false-positive claim.",
        source_reading_scope="Partial primary source and indexed text distinguished from full text; CV PDF preflight unavailable; no unsupported page anchors.")
    v.dump(OUT/"delivery_validation.json",output)
    files=[p for p in OUT.rglob("*") if p.is_file() and "tmp" not in p.parts
           and p.name!="delivery_manifest.json" and not p.name.endswith(".log")]
    files += [ROOT/p for p in nav["modified"]+nav["created"]]
    files += [Path(v.__file__),ROOT/"scripts/rp1/compare_full_task_v21.py",
              ROOT/"scripts/rp1/mechanism_checks_v21.py",ROOT/"scripts/rp1/report_full_task_v21.py",
              ROOT/"scripts/rp1/publish_navigation_v21.py",Path(__file__),v.CFG]
    hashed={str(p.relative_to(ROOT)):v.sha(p) for p in sorted(set(files))}
    v.dump(OUT/"delivery_manifest.json",dict(created=v.g.base.now(),files=len(hashed),sha256=hashed))
    print(json.dumps(output,ensure_ascii=False,indent=2))
    print("Manifest files",len(hashed),flush=True)
if __name__=="__main__":main()
