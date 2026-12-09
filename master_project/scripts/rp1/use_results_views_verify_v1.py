"""Independent checks of the presentation join, numeric deltas and scope counts."""
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_use_results_views_v1'
AUDIT=ROOT/'results/rp1_use_results_views_v1'


def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def main():
    original=rows(ROOT/'reports/rp1_use_unified_v1/unified_evaluation_main_table.csv')
    target=rows(OUT/'grouped_use_results.csv')
    source={r['evidence_id']:r for r in original};view={r['evidence_id']:r for r in target}
    assert len(source)==len(view)==971 and source.keys()==view.keys()
    checked=0
    for eid,r in view.items():
        s=source[eid]
        for k in ['dataset','method','module','source_table','source_sha256']:
            assert r[k]==s[k],(eid,k)
        assert r['detection']==s['detection_passes']+'/'+s['repeats'],eid
        if s['module']=='primary':
            raw=json.loads(s['source_row'])
            a=raw.get('full_represented_primary');b=raw.get('full_watermarked_primary')
            if isinstance(a,list) and isinstance(b,list) and len(a)==len(b):
                d=[y-x for x,y in zip(a,b) if isinstance(x,(float,int)) and isinstance(y,(float,int))]
                if d:
                    f=lambda x:format(x,'.7g')
                    expected=f(min(d)) if min(d)==max(d) else f(min(d))+' ～ '+f(max(d))
                    assert r['delta']==expected,(eid,r['delta'],expected)
                    checked+=1
        assert '2q' not in r['metric'] and '4q' not in r['metric']
    groups=defaultdict(list)
    for r in target:groups[r['comparison_group']].append(r)
    for g,rr in groups.items():
        assert len({(r['dataset'],r['module'],r['input_variant'],r['scoring_scope'],r['information_bits'],r['original_required']) for r in rr})==1,g
        assert all(int(r['same_group_rows'])==len(rr) for r in rr)
    overview=rows(OUT/'dataset_overview.csv')
    assert len(overview)==22
    for r in overview:
        n=int(r['methods'])
        assert sum(int(r[k]) for k in ('detection_all','detection_some','detection_none'))==n
        assert sum(int(r[k]) for k in ('exact_all','exact_some_changed','exact_unknown'))==n
        assert n==sum(x['dataset']==r['dataset'] and x['module']=='primary' for x in target)
    assert sum(int(r['methods']) for r in overview)==618
    assert len(rows(OUT/'primary_use_results.csv'))==618
    assert len(rows(OUT/'zero_verification.csv'))==132
    assert len(rows(OUT/'incompatible.csv'))==130
    cases=rows(OUT/'representative_cases.csv')
    assert len(cases)==7
    for r in cases:
        v=view[r['evidence_id']]
        assert r['method']==v['method'] and r['watermarked']==v['watermarked'] and r['delta']==v['delta']
    page=(OUT/'index.html').read_text()
    payload=json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>',page,re.S)[1])
    assert len(payload['rows'])==971
    for r in payload['rows']:
        v=view[r['evidence_id']]
        for k in ('raw','represented','watermarked','delta','output_change'):
            assert r[k]==v[k]
    frozen=json.loads((AUDIT/'verification.json').read_text())
    for p,h in frozen['source_hashes'].items():
        assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
    assert frozen['missing_original_artifact_count']==0
    result=dict(status='PASS',evidence_ids_checked=len(view),primary_paired_deltas_checked=checked,
                dataset_partition_checks=22,case_rows_checked=7,html_csv_consistency_rows=971,
                preserved_source_files=len(frozen['source_hashes']),comparison_groups=len(groups),
                experimental_reruns=0)
    (AUDIT/'presentation_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
