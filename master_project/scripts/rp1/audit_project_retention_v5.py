"""Read-only retention inventory; only removes this batch's unusable partial ZIP."""
from pathlib import Path
from collections import defaultdict
import csv,hashlib,json,os,sys
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1.numerical_methods_v2 import read,write,sha
OUT=ROOT/'reports/project_retention_v5'
CANDIDATES=['results/rq2_artifact_v1.42','results/rq2_native_v1.68','results/rq2_v1.43','SciWaterBench/results/baselines_v0.7','SciWaterBench/artifacts/mvp_v0.2.1','data/raw/eurosat_precheck']

def main():
    OUT.mkdir(parents=True,exist_ok=True);protected=set();reasons=defaultdict(set)
    for name in ['manifest.json','dependency_addendum.json']:
        p=ROOT/'results/rp1_legacy_uniform_v4'/name
        for rel in read(p)['files']:protected.add(rel);reasons[rel].add('current_v4_seal')
    for p in (ROOT/'configs/rp1/domain_expansion_v5').glob('D*.json'):
        for rel in read(p)['files']:protected.add(rel);reasons[rel].add('new_v5_frozen_input')
    for prefix in ['results/rp1_confirmation_v2/sdeim','results/rp1_three_adapted_v4']:
        for p in (ROOT/prefix).rglob('*'):
            if p.is_file():rel=str(p.relative_to(ROOT));protected.add(rel);reasons[rel].add('shared_historical_task_model_or_runtime')
    # ST-Mark source snapshots remain source code even though under results/.
    for p in (ROOT/'SciWaterBench/results/baseline_phase1/source').glob('*'):
        if p.is_file():rel=str(p.relative_to(ROOT));protected.add(rel);reasons[rel].add('historical_author_source')
    rows=[];summary=[]
    with (OUT/'candidate_files.jsonl').open('w') as stream:
        for prefix in CANDIDATES:
            total=0;count=0;protected_bytes=0;protected_count=0
            for p in (ROOT/prefix).rglob('*'):
                if not p.is_file():continue
                rel=str(p.relative_to(ROOT));size=p.stat().st_size;total+=size;count+=1;keep=rel in protected
                protected_bytes+=size if keep else 0;protected_count+=int(keep)
                stream.write(json.dumps(dict(path=rel,bytes=size,keep=keep,reason=sorted(reasons[rel]) if keep else ['no_direct_current_reference_found; historical citation and rebuild audit still required'],delete_authorized=False),ensure_ascii=False)+'\n')
            summary.append(dict(directory=prefix,bytes=total,GiB=round(total/2**30,3),files=count,protected_files=protected_count,protected_bytes=protected_bytes,status='review_candidate_not_approved_for_deletion'))
    write(OUT/'candidate_directories.json',summary);write(OUT/'protected_paths.json',sorted(protected))
    partial=ROOT/'data/raw/domain_expansion_v5/higgs/source.zip';deleted=[]
    if partial.exists():
        # Our own interrupted download never entered a prepared input or task.
        dependencies=[rel for p in (ROOT/'configs/rp1/domain_expansion_v5').glob('D*.json') for rel in read(p)['files']]
        assert str(partial.relative_to(ROOT)) not in dependencies
        metadata=read(ROOT/'data/derived/domain_expansion_v5/D23/metadata.json');assert str(partial.relative_to(ROOT)) not in metadata['source_files']
        receipt=dict(path=str(partial.relative_to(ROOT)),bytes=partial.stat().st_size,sha256=sha(partial),reason='This batch interrupted unusable full ZIP; official100000row CSV and provenance retained; not any historical experiment')
        write(OUT/'own_partial_download_cleanup_plan.json',receipt);partial.unlink();deleted.append(receipt)
    elif (OUT/'cleanup_completed.json').exists():deleted=read(OUT/'cleanup_completed.json')['deleted_files']
    write(OUT/'cleanup_completed.json',dict(deleted_files=deleted,reclaimed_bytes=sum(r['bytes'] for r in deleted),historical_files_deleted=0,raw_official_csv_retained=True))
    lines=['# 项目保留与清理盘点 v5','','旧实验不在本轮直接删除。下表为审查候选，未被当前清单直接引用不等于可安全删除。RQ2目录属于RP1历史研究，不是已终止RP2。','','| 目录 | GiB | 文件数 | 直接保护文件 | 状态 |','|---|---:|---:|---:|---|']
    for r in summary:lines.append(f"| {r['directory']} | {r['GiB']} | {r['files']} | {r['protected_files']} | 待引用与可重建性核查、待删除确认 |")
    lines+=['','保护清单包括当前封存依赖、本批输入、共享模型/动态库和作者源码。只做当前清单并集，尚非所有历史论文引用的完整传递依赖证明。','',f"本轮仅清理自己中止的无效HIGGS ZIP下载，释放{sum(r['bytes'] for r in deleted)/2**20:.2f}MiB；原始CSV子集、来源收据、有效数据归档、旧实验均保留。",'','逐文件候选见candidate_files.jsonl；delete_authorized均为false，目录大小不能直接当作可回收空间。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n');print(json.dumps(dict(candidate_directories=summary,cleanup=deleted),ensure_ascii=False))
if __name__=='__main__':main()
