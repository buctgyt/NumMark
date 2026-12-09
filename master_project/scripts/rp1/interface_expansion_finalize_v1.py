"""Final merge/statistics/current-document checks, without rerunning experiments."""
import csv,json,hashlib,re
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"reports/rp1_interface_expansion_v1"
def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
old=rows(ROOT/"reports/rp1_scientific_expansion_v2/three_experiments_master.csv")
new=rows(OUT/"three_experiments_master.csv")
pairs={(r["dataset"],r["method"]) for r in rows(OUT/"main_table.csv")}
assert len(pairs)==21 and len(new)==880
for a,b in zip(old,new):
    assert (a["dataset"],a["method"])==(b["dataset"],b["method"])
    if (a["dataset"],a["method"]) not in pairs:assert all(a[k]==b[k] for k in a)
    else:assert a["status"]=="incompatible" and b["status"]=="evaluated_including_failures"
eold=rows(ROOT/"reports/rp1_scientific_expansion_v2/experiment2_main.csv")
enew=rows(OUT/"experiment2_main.csv")
assert len(eold)==1143 and len(enew)==1164
assert all(all(b[k]==v for k,v in a.items()) for a,b in zip(eold,enew))
stat=rows(OUT/"statistics_by_field.csv")
assert len(stat)==4662
for r in stat:
    for metric in ["mean","variance"]:
        delta=float(r["watermarked_"+metric])-float(r["represented_"+metric])
        assert np.isclose(delta,float(r[metric+"_change"]),rtol=0,atol=1e-12),(r,metric)
# Independent support-level statistic checks for the first field of every stored validation artifact.
for did,method in sorted(pairs):
    for repeat in range(3):
        p=ROOT/"results/rp1_interface_expansion_v1/execution"/did/method/"validation"/f"r{repeat}"/"candidate.npz"
        with np.load(p,allow_pickle=False) as z:v=z["values"].reshape(-1,z["values"].shape[-1])[:,0].astype(np.float64)
        group=[r for r in stat if r["dataset"]==did and r["method"]==method and int(r["repeat"])==repeat and r["scope"]=="embedding_input"]
        r=group[0]
        assert np.isclose(float(r["watermarked_mean"]),v.mean(),rtol=1e-12,atol=1e-12)
        assert np.isclose(float(r["watermarked_variance"]),((v-v.mean())**2).mean(),rtol=1e-12,atol=1e-12)
ct=Counter(r["method"] for r in new if r["status"] in {"complete","evaluated_including_failures"})
assert sum(n==22 for n in ct.values())==31
assert sum(r["status"] in {"complete","evaluated_including_failures"} and r["group"]!="zero_watermark" for r in new)==639
for f in ["src/watermark/benchmark/interface_expansion_v1.py","scripts/rp1/interface_expansion_v1.py"]:
    freeze=json.loads((ROOT/"configs/rp1/interface_expansion_v1/batch_freeze.json").read_text())
    assert sha(ROOT/f)==freeze["sources"][f]
audit={(r["dataset"],r["method"]):r for r in rows(ROOT/"reports/rp1_coverage_reaudit_v1/coverage_audit.csv")}
datasets=sorted({r["dataset"] for r in new});methods=sorted(ct)
symbol={}
for r in new:
    cat=audit[r["dataset"],r["method"]]["audit_category"]
    symbol[r["method"],r["dataset"]]="E" if r["status"] in {"complete","evaluated_including_failures"} else {"representation_adaptation":"B","mechanism_review":"C","encoding_degeneracy":"F"}[cat]
matrix="# 最新40方法×22数据集覆盖矩阵\n\nE=已完成评价（包括失败）；B=表示适配候选；C=机制待核查；F=已测编码退化。本批21个A候选均转入E；不能据此推断检测有效。\n\n"
matrix+="| 方法 | "+" | ".join(datasets)+" |\n|---|"+"---|"*len(datasets)+"\n"
matrix+="\n".join("| "+m+" | "+" | ".join(symbol[m,d] for d in datasets)+" |" for m in methods)+"\n"
(OUT/"coverage_matrix.md").write_text(matrix)
result=dict(passed=True,master_rows=880,unchanged_old_master_rows=859,preserved_use_rows=1143,new_use_rows=21,
    field_statistic_rows=4662,independent_first_field_checks=63,full_coverage_methods=31,direct_evaluated=639,
    checks="source/merge preservation; statistic delta consistency; first-field mean/variance; frozen code; complete matrix",
    outputs_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!="final_checks.json"})
(OUT/"final_checks.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
print({k:v for k,v in result.items() if k!="outputs_sha256"})
