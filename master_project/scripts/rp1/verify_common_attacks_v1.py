"""Check counts, paired realizations, provenance, and result-to-utility joins."""
from pathlib import Path
import sys,json,collections,csv,zipfile,xml.etree.ElementTree as ET
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import common_attacks_v1 as c

def main():
    cfg=c.msg.A.read(c.CFG);ph=c.msg.A.sha(c.CFG)
    # Structural test with full tensor records. This checks actual attack code,
    # including donor identities and mixed-attack disjointness, not an imitation.
    original=np.arange(120*4*2,dtype=float).reshape(120,4,2)+1
    ctx=dict(raw=original[:40],idx=np.arange(40),a=dict(values=original,split=np.r_[np.full(40,3),np.ones(80,int)],row_ids=np.array([f'row{i}' for i in range(120)])))
    checks=0
    for seed in (0,1,29):
        for attack in c.ATTACKS:
            previous=None
            for level in c.LEVELS:
                z=c.mapping(ctx,attack,level,seed);y=c.forest.transform(ctx,ctx['raw'],z)
                sets=[set(z[k]) for k in ('deleted','updated','replaced','zeroed')]
                assert sum(map(len,sets))==len(set().union(*sets))
                assert len(y)==40-len(z['deleted']) and y.shape[1:]==(4,2)
                assert np.all(ctx['a']['split'][z['donors']]==1)
                assert not set(z['donors'])&set(ctx['idx'])
                ids=ctx['idx'].copy();ids[z['replaced']]=z['donors'][z['replaced']]
                assert np.array_equal(z['indices'],ids[z['keep']])
                if attack=='zero':assert np.all(y[z['zeroed']]==0)
                if previous is not None:
                    for a,b in zip(previous,sets):assert a<=b
                previous=sets;checks+=1
    source_count=0
    for p,h in cfg['sources'].items():assert c.msg.sha(p)==h,p;source_count+=1
    report_sources=c.msg.A.read(ROOT/'reports/rp1_common_attacks_v1/source_manifest.json')
    for p,h in report_sources.items():assert c.msg.sha(p)==h,p
    addenda=[]
    for filename,resultfile in [('presence_cache_addendum.json','presence-cache-verification.json'),('sdhsw_cache_addendum.json','sdhsw-cache-verification.json')]:
        p=c.CFG.parent/filename
        if p.exists():
            add=c.msg.A.read(p);assert add['base_protocol_sha256']==ph
            assert c.msg.sha(add['implementation'])==add['implementation_sha256']
            assert c.msg.A.read(c.OUT/resultfile)['status']=='passed'
            addenda.append(filename)
    counts=collections.Counter();failures=collections.Counter();missing=[];identities=set();source_manifest={}
    for j in cfg['jobs']:
        assert c.jobid(j) not in identities;c.source_check(j);identities.add(c.jobid(j))
        if 'reuse' in j:counts['reused_jobs']+=1;continue
        p=c.path(j)/'complete.json'
        if not p.exists():missing.append(c.jobid(j));continue
        r=c.msg.A.read(p);assert r['status']=='complete' and r['protocol_sha256']==ph
        counts[j['kind']+'_jobs']+=1;source_manifest[c.msg.rel(p)]=c.msg.A.sha(p)
        assert len(r['records'])==(1 if j['kind']=='zero' else 3)
        expected={(a,l,s) for a in c.ATTACKS if not c.blocked(j,a) for l in c.LEVELS for s in c.SEEDS}
        for rr in r['records']:
            aa=rr['observations'];observed=[(a['attack'],a['level'],a['seed']) for a in aa]
            assert len(observed)==len(set(observed)) and set(observed)==expected,(c.jobid(j),rr['repeat'])
            assert rr['protocol_sha256']==ph
            counts[j['kind']+'_observations']+=len(aa)
            if j['kind']=='message':assert rr['clean']['ber']==0
            for a in aa:
                if j['kind']=='message':
                    if a['status']=='evaluated':assert 0<=a['ber']<=1
                    else:assert a['ber'] is None;failures['message']+=1
                else:
                    for field in ('positive','wrong_key'):
                        v=a[field]
                        if v['status']=='evaluated':assert isinstance(v['accepted'],bool)
                        else:assert v['accepted'] is None;failures[j['kind']+'_'+field]+=1
                    if j['kind']=='zero':assert 0<=a['effective_records']<=a['selected_records']
    table=list(csv.DictReader(open(ROOT/'reports/rp1_common_attacks_v1/共同攻击与用途结果.csv',encoding='utf-8-sig')))
    master={r['config_id']:r for r in csv.DictReader(open(ROOT/'reports/rp1_protection_utility_master_v2/results_master.csv',encoding='utf-8-sig'))}
    historical=list(csv.DictReader(open(ROOT/'reports/rp1_protection_utility_master_v2/attacks_by_configuration.csv',encoding='utf-8-sig')))
    historical_errors=sum(int(r['decoder_failures']) for r in historical if r['attack'] in c.ATTACKS)
    assert sum(int(r['解码异常次数'] or 0) for r in table if r['来源'].startswith('reports/'))==historical_errors
    for row in table:
        original=master[row['配置ID']]
        assert row['模型变化均值']==original['ML_change_mean']
        assert row['科学总影响']==original['science_summary']
        if row['功能']!='zero':assert row['输入总NRMSE']==original['total_NRMSE_input']
    from scripts.rp1.report_common_attacks_v1 import extra_science
    supplemental=extra_science()
    for row in table:
        if row['配置ID'] in supplemental:assert row['后续补齐的科学总影响']==supplemental[row['配置ID']]['summary']
    workbook=ROOT/'reports/rp1_common_attacks_v1/五类共同攻击清单与结果.xlsx'
    with zipfile.ZipFile(workbook) as z:
        assert z.testzip() is None
        for name in z.namelist():
            if name.endswith('.xml'):ET.fromstring(z.read(name))
    result=dict(status='passed' if not missing else 'partial',protocol_sha256=ph,source_files_unchanged=source_count,report_sources_verified=len(report_sources),attack_semantic_checks=checks,counts=dict(counts),
        new_native_failures_preserved=dict(failures),historical_decoder_failures_preserved=historical_errors,missing_jobs=missing,utility_joins_checked=len(table),supplemental_science_configs=len(supplemental),verified_equivalence_addenda=addenda,workbook_xml_valid=True,
        limitations='Conditional on fixed saved inputs/credentials and frozen receiver implementations; no population FPR guarantee or generalization to untested parameters.')
    c.write(ROOT/'reports/rp1_common_attacks_v1/verification.json',result)
    c.write(ROOT/'reports/rp1_common_attacks_v1/verified_results_manifest.json',source_manifest)
    print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
