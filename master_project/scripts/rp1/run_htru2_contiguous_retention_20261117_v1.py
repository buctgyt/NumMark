"""Single-run centered record retention on saved HTRU2 carriers.

The stored record order is a tabular order, not a temporal trajectory. This
protocol differs from both random deletion and legacy T08 hash selection.
"""
import argparse, csv, hashlib, html, json, math, os, sys, time, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts/rp1'), str(ROOT/'src'), str(ROOT)]
import numpy as np
from robustness_single_config_v1 import load, dump, sha, rel, now, key, payload, saved_carrier
from benchmark_contract_v1 import require_admission, native_information_bits, score_information_bits
from run_htru2_deletion_extension_20261117_v1 import metadata, native_generic, QNS, COMPACT, FAR
OUT = ROOT/'reports/rp1_htru2_contiguous_retention_20261117_v1'
CFG = ROOT/'configs/rp1/htru2_contiguous_retention_20261117_v1.json'
PRIOR = ROOT/'reports/rp1_htru2_deletion_extension_20261117_v1'
CLOSE = ROOT/'reports/rp1_htru2_robustness_closure_20261115_v1'
OLD = ROOT/'reports/rp1_robustness_20261115_v1'
PERCENTAGES = [100,90,80,70,60,50,40,30,20,10]


def claim(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(record, f, ensure_ascii=False)


def centered_rows(n, percent):
    if not isinstance(n, int) or n < 1 or not isinstance(percent, int) or not 1 <= percent <= 100:
        raise ValueError('positive record count and integer retention percentage required')
    count = (percent*n + 99)//100  # Exact ceil, without floating-point boundary error.
    start = (n-count)//2
    return list(range(start, start+count))


def tests():
    checks = 0
    for n in [1,2,3,9,10,99,100,101,3580]:
        previous = set(range(n))
        for percent in PERCENTAGES:
            rows = centered_rows(n, percent)
            assert len(rows) == math.ceil(percent*n/100)
            assert rows == list(range(rows[0], rows[-1]+1))
            assert set(rows) <= previous
            assert 0 <= rows[0] <= rows[-1] < n
            assert abs(rows[0] - (n-1-rows[-1])) <= 1
            previous = set(rows); checks += 5
    for args in [(0,10),(10,0),(10,101),(10,10.5)]:
        try: centered_rows(*args)
        except ValueError: checks += 1
        else: raise AssertionError(args)
    assert len({tuple(centered_rows(3580,p)) for p in PERCENTAGES}) == 10
    checks += 1
    return dict(status='PASS', checks=checks, real_extractions=0)


def carrier_and_ids(spec, meta):
    x = np.load(ROOT/spec['carrier']) if spec['method']==FAR else saved_carrier(spec['row'],meta)
    ids = np.load(ROOT/spec['ids']) if spec['method']==FAR else np.array(['htru2/'+str(i) for i in meta['ids']])
    assert x.shape == (3580,8) and ids.shape == (3580,)
    assert len(set(ids.tolist())) == 3580
    return x, ids


def prepare():
    assert not (OUT/'run_manifest.json').exists(), 'Already frozen'
    assert not (OUT/'batch_started.json').exists(), 'Already started'
    OUT.mkdir(parents=True,exist_ok=True)
    source = load(PRIOR/'sources.json'); assert len(source)==19
    old_plans = load(OLD/'datasets/htru2/attacks.json')
    assert not any(p['kind'].startswith('crop') for p in old_plans)
    # There was no HTRU2 continuous-record crop protocol in the historical batches.
    existing = list((OUT/'conditions').glob('**/started.json'))
    assert not existing
    baseline = [r for r in load(CLOSE/'main_results.json') if r['attack']=='baseline']
    meta = metadata(); specs=[]; files={}
    def protect(p):
        p=Path(p)
        if p.is_file(): files[rel(p)]=sha(p)
    for spec in source:
        method=spec['method']; admission=require_admission(method,'htru2','S1')
        base=next(r for r in baseline if r['method']==method)
        assert base['recovery']['ber']==0 and base['information_bits']==spec['bits']
        for p in admission['approved_source_sha256']: protect(ROOT/p)
        x,ids=carrier_and_ids(spec,meta)
        assert np.array_equal(ids,np.array(['htru2/'+str(i) for i in meta['ids']]))
        enriched=dict(spec, baseline=base, carrier_shape=list(x.shape))
        enriched['fixed_parameters_source']=spec['row']['source_config'] if 'row' in spec else 'configs/rp1/farfoura_robustness_v2.json'
        enriched['baseline_evidence']=rel(ROOT/spec['source']/'result.json')
        protect(ROOT/enriched['fixed_parameters_source'])
        if 'row' in spec:
            assert spec['row']['eligible'] and spec['row']['checks']['status']=='valid'
            enriched['baseline_field_budget_checks']=spec['row']['checks']
            protect(ROOT/spec['row']['source_config'])
        else:
            b=load(ROOT/spec['source']/'result.json'); assert b['gate_passed']
            enriched['baseline_field_budget_checks']=b
        if spec.get('identity'):
            identity=load(ROOT/spec['identity'])
            assert identity['canonical_public_ids']==sorted(ids.tolist())
            protect(ROOT/spec['identity'])
        for p in (ROOT/spec['source']).rglob('*'): protect(p)
        for field in ['carrier','ids','side']:
            if spec.get(field): protect(ROOT/spec[field])
        protect(ROOT/base['source'])
        specs.append(enriched)
    plans=[]
    for percent in PERCENTAGES[1:]:
        rows=centered_rows(3580,percent)
        plans.append(dict(id=f'crop_records_center_retained_{percent}pct',kind='crop_records_center',target_retained_percent=percent,level=percent/100,rows=rows,cols=list(range(8)),start_index=rows[0],stop_index_exclusive=rows[-1]+1,actual_retained_fraction=len(rows)/3580,actual_retained_cells=len(rows)*8,original_cells=3580*8))
    config=dict(authorization='用户明确要求立即开展最小可恢复数据保留比例实验；HTRU2既有载体，单条件一次。',dataset='htru2',stage='S1',output=rel(OUT),alpha=.01,information_bits='SelfID及3种零水印32位，其余64位；分别标示',methods=[r['method'] for r in specs],target_retained_percent=PERCENTAGES,records=3580,fields=meta['features'],protocol='centered_contiguous_record_subset_v1',selection_rule='k=ceil(q*N); start=floor((N-k)/2); original stored rows[start:start+k], all eight fields',order_semantics='原始存盘记录顺序，不代表时间连续；不按标签或数值重排',relation_to_T08='本次显式连续记录协议替代该批次的T08表格哈希选择；不改写旧协议或旧随机删除结果',message='SHA256(K1-utility-20261114/message) first 32/64 bits',key='SHA256(K1-utility-20261114/key)',repeats=1,automatic_retry=False,new_extractions=171,reused_baselines=19,workers=6,new_embedding=0,new_training=0,new_utility=0,extra_ecc_crc=False,receiver_rule='frozen reviewed native receiver; no expected bits passed to extraction; original information-bit denominator; erasures are errors',minimum_rule='min(actual retained cells/original cells) over tested BER=0 conditions including reused baseline; no monotonic assumption; 10% passing means measured boundary reached, not exact threshold',zero_watermark_note='三种零水印单列；CuiXu2020已有特征退化证据，BER保持不证明鉴别能力',budget_rule='沿用原载体登记的NRMSE预算B=0.01、逐单元0.01×训练字段标准差及字段约束；原始通过证据逐算法冻结，不修改参数')
    dump(CFG,config); dump(OUT/'sources.json',specs); dump(OUT/'attack_plans.json',plans)
    dump(OUT/'synthetic_tests.json',tests())
    # Freeze only experiment dependencies; reading pointers and other report builders may advance.
    for folder in ['scripts/rp1','src/watermark']:
        for p in (ROOT/folder).rglob('*.py'): protect(p)
    protect(ROOT/'scripts/rp1/scpw_fast_v8.so')
    for p in [CFG,OUT/'sources.json',OUT/'attack_plans.json',OUT/'synthetic_tests.json',PRIOR/'sources.json',CLOSE/'main_results.json',CLOSE/'display_summary.json',OLD/'datasets/htru2/metadata.json',OLD/'datasets/htru2/attacks.json',ROOT/'configs/rp1/robustness_single_config_v1.json',ROOT/'configs/rp1/benchmark_registry_v1.json']: protect(p)
    dump(OUT/'preflight.json',dict(status='PASS',source_methods=19,modified_methods=16,zero_methods=3,no_prior_htru2_crop=True,old_attack_kinds=sorted({p['kind'] for p in old_plans}),baseline_BER_zero=19,identical_public_ids=True,synthetic_checks=tests()['checks']))
    dump(OUT/'run_manifest.json',dict(created_utc=now(),files=files,config=config,python=sys.version,numpy=np.__version__))
    print('PREPARED: 171 new extractions + 19 reused baselines',flush=True)


def validate():
    files=load(OUT/'run_manifest.json')['files']
    for p,digest in files.items(): assert sha(ROOT/p)==digest,p
    for spec in load(OUT/'sources.json'): require_admission(spec['method'],'htru2','S1')
    return len(files)


def extract_once(spec, received, ids, meta, plan, side, identity):
    """No expected message or original carrier is an input to this function."""
    method=spec['method']; columns=spec['mutable_columns']
    ix=[meta['features'].index(n) for n in columns]; q=np.asarray(spec['quantum'])
    if method in QNS:
        from qns_deletion_receivers_v4 import extract
        native=extract(method,received[:,ix],ids,columns,key(),q,side,identity)
        bits=native['bits']
    elif method in COMPACT:
        from htru2_deletion_receivers_v2 import extract
        native=extract(method,received[:,ix],ids,key(),q,side,identity)
        bits=native['bits']
    elif method==FAR:
        from farfoura_rowwise_v2 import extract
        native=extract(received[:,ix],ids,columns,key(),q,side)
        bits=native_information_bits(method,native,spec['bits'])
    else:
        native=native_generic(spec,meta,received,plan,side)
        bits=native['final_information_bits']
    return native,np.asarray(bits,dtype=np.int8)


def worker(method):
    require_admission(method,'htru2','S1')
    spec=next(r for r in load(OUT/'sources.json') if r['method']==method)
    meta=metadata(); x,public=carrier_and_ids(spec,meta)
    side=load(ROOT/spec['side']) if spec.get('side') else {}
    identity=load(ROOT/spec['identity']) if spec.get('identity') else None
    results=[]
    for plan in load(OUT/'attack_plans.json'):
        dest=OUT/'conditions'/method/plan['id']
        claim(dest/'started.json',dict(at=now(),automatic_retry=False,config_sha256=sha(CFG)))
        try:
            rows=np.asarray(plan['rows'],dtype=np.int64)
            np.save(dest/'rows.npy',rows); np.save(dest/'received_ids.npy',public[rows]); np.save(dest/'attacked.npy',x[rows])
            received=np.load(dest/'attacked.npy'); ids=np.load(dest/'received_ids.npy')
            start=time.monotonic()
            native,bits=extract_once(spec,received,ids,meta,plan,side,identity)
            seconds=time.monotonic()-start
            dump(dest/'native.json',native)
            recovery=score_information_bits(bits,payload(spec['bits']))
            result=dict(method=method,zero=spec['zero'],information_bits=spec['bits'],dataset='htru2',stage='S1',alpha=None if spec['zero'] else .01,attack=plan['kind'],target_retained_percent=plan['target_retained_percent'],actual_retained_fraction=plan['actual_retained_fraction'],remaining_records=len(rows),original_records=3580,actual_retained_cells=len(rows)*8,original_cells=28640,recovery=recovery,status='completed',origin='single_new_extraction',receiver=spec['receiver'],seconds=seconds,source=rel(dest/'result.json'),hashes={n:sha(dest/n) for n in ['rows.npy','received_ids.npy','attacked.npy','native.json']})
            dump(dest/'result.json',result); results.append(result)
            print(method,plan['target_retained_percent'],recovery['ber'],flush=True)
        except Exception as exc:
            dump(dest/'exception.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc(),automatic_retry=False))
            raise
    return results


def run():
    validate(); claim(OUT/'batch_started.json',dict(at=now(),automatic_retry=False))
    results=[]; failures=[]
    for spec in load(OUT/'sources.json'):
        b=spec['baseline']
        results.append(dict(method=spec['method'],zero=spec['zero'],information_bits=spec['bits'],dataset='htru2',stage='S1',alpha=None if spec['zero'] else .01,attack='baseline',target_retained_percent=100,actual_retained_fraction=1.,remaining_records=3580,original_records=3580,actual_retained_cells=28640,original_cells=28640,recovery=b['recovery'],status='completed',origin='reused_baseline',source=b['source']))
    with ProcessPoolExecutor(max_workers=6) as pool:
        futures={pool.submit(worker,s['method']):s['method'] for s in load(OUT/'sources.json')}
        for future in as_completed(futures):
            try: results.extend(future.result())
            except Exception as exc: failures.append(dict(method=futures[future],error=str(exc)))
            dump(OUT/'progress.json',dict(completed=len(results),total=190,failures=failures))
    dump(OUT/'results.json',results)
    dump(OUT/'completion.json',dict(status='completed' if len(results)==190 and not failures else 'incomplete',results=len(results),new_extractions=sum(r['origin']=='single_new_extraction' for r in results),reused_baselines=19,failures=failures,new_embedding=0,new_training=0))
    if failures: raise RuntimeError(str(failures))
    verify(); publish()


def verify():
    frozen=validate(); results=load(OUT/'results.json'); assert len(results)==190
    assert len({(r['method'],r['target_retained_percent']) for r in results})==190
    specs={r['method']:r for r in load(OUT/'sources.json')}; meta=metadata(); checks=0
    for method,spec in specs.items():
        x,public=carrier_and_ids(spec,meta)
        for r in [v for v in results if v['method']==method]:
            assert r['recovery']==score_information_bits(r['recovery']['extracted_bits'],payload(spec['bits'])); checks+=1
            assert r['information_bits']==spec['bits']; checks+=1
            if r['origin']=='reused_baseline':
                assert r['recovery']==spec['baseline']['recovery']; checks+=1; continue
            dest=(ROOT/r['source']).parent; rows=centered_rows(3580,r['target_retained_percent'])
            assert np.array_equal(np.load(dest/'rows.npy'),rows)
            assert np.array_equal(np.load(dest/'attacked.npy'),x[rows])
            assert np.array_equal(np.load(dest/'received_ids.npy'),public[rows]); checks+=3
            native=load(dest/'native.json'); bits=native['bits'] if 'bits' in native else native['final_information_bits']
            assert list(bits)==r['recovery']['extracted_bits']; checks+=1
            assert r['remaining_records']==len(rows) and r['actual_retained_fraction']==len(rows)/3580 and r['actual_retained_cells']==8*len(rows); checks+=1
            for name,digest in r['hashes'].items(): assert sha(dest/name)==digest; checks+=1
    dump(OUT/'verification.json',dict(status='PASS',checks=checks,frozen_source_files_unchanged=frozen,results=190,new_extractions=171,reused_baselines=19,verification_extractions=0))
    print('VERIFICATION PASS',checks,'checks;',frozen,'unchanged frozen files',flush=True)


def write_csv(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def publish():
    assert load(OUT/'verification.json')['status']=='PASS'
    results=load(OUT/'results.json'); methods=load(CFG)['methods']; summaries=[]; plot=[]; flat=[]
    for method in methods:
        rows=sorted([r for r in results if r['method']==method],key=lambda r:r['actual_retained_fraction'])
        good=[r for r in rows if r['recovery']['ber']==0]; minimum=min(good,key=lambda r:r['actual_retained_fraction'])
        zero=rows[0]['zero']; bits=rows[0]['information_bits']
        summaries.append(dict(method=method,group='零水印' if zero else '修改型',information_bits=bits,minimum_tested_retained_fraction=minimum['actual_retained_fraction'],minimum_tested_retained_percent=100*minimum['actual_retained_fraction'],remaining_records=minimum['remaining_records'],passing_levels_percent=[r['target_retained_percent'] for r in good],lower_grid_boundary_passed=minimum['target_retained_percent']==10,nonmonotone_BER=any(a['recovery']['ber']<b['recovery']['ber'] for a,b in zip(rows,rows[1:])),scope_note='CuiXu2020已有特征退化证据；单列，不据此判断鉴别能力' if method.startswith('CuiXu') else '最低测试档仍通过，未确定恢复边界' if minimum['target_retained_percent']==10 else '固定居中窗口、已测梯度内的最小值'))
        plot.append(dict(method=method,zero=zero,information_bits=bits,x_retained_percent=[100*r['actual_retained_fraction'] for r in rows],ber=[r['recovery']['ber'] for r in rows],remaining_records=[r['remaining_records'] for r in rows]))
        for r in rows:
            flat.append(dict(method=method,group='零水印' if zero else '修改型',information_bits=bits,target_retained_percent=r['target_retained_percent'],actual_retained_percent=r['actual_retained_fraction']*100,remaining_records=r['remaining_records'],original_records=3580,errors=r['recovery']['errors'],erasures=r['recovery']['erasures_counted_as_errors'],BER=r['recovery']['ber'],origin=r['origin'],source=r['source']))
    dump(OUT/'minimum_retention.json',summaries); dump(OUT/'plot_series.json',plot)
    write_csv(OUT/'逐条件结果.csv',flat)
    write_csv(OUT/'最小可恢复数据保留比例.csv',[{**r,'passing_levels_percent':','.join(map(str,r['passing_levels_percent']))} for r in summaries])
    esc=html.escape
    def table(group):
        body=''
        for r in summaries:
            if r['group']!=group: continue
            body+='<tr>'+''.join('<td>'+esc(str(v))+'</td>' for v in [r['method'],r['information_bits'],f"{r['minimum_tested_retained_percent']:g}%",r['remaining_records'],'、'.join(map(str,r['passing_levels_percent'])),r['scope_note']])+'</tr>'
        return '<h2>'+group+'</h2><table><tr><th>算法</th><th>信息位</th><th>最小已测保留比例</th><th>保留记录</th><th>BER=0的保留档位（%）</th><th>解释</th></tr>'+body+'</table>'
    counts={g:sum(r['group']==g and r['lower_grid_boundary_passed'] for r in summaries) for g in ['修改型','零水印']}
    document='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>HTRU2最小可恢复数据保留比例</title><style>body{font:17px/1.6 sans-serif;color:#111;max-width:1250px;margin:36px auto;padding:0 20px}table{border-collapse:collapse;width:100%;font-size:15px}td,th{border:1px solid #ccc;padding:9px;text-align:left}th{background:#eff4f7}h1{font-size:28px}h2{font-size:22px}</style><h1>HTRU2最小可恢复数据保留比例</h1>'''
    document+=f'<p>已完成19种方法的连续记录截取评价：171次新提取，19项无攻击结果复用，无重新嵌入或训练。16种修改型中，{counts["修改型"]}种在仅保留10%记录时仍达到BER=0；3种零水印中有{counts["零水印"]}种达到该值。</p>'
    document+='<p>固定HTRU2评价集3580条记录、8个字段；修改型沿用α=0.01的既有载体及各自参数。从原始存盘顺序居中截取，依次保留90%、80%、70%、60%、50%、40%、30%、20%、10%；100%复用无攻击结果。各方法采用相同窗口、记录标识及字段。此处的连续是表格记录顺序，不代表时间连续。</p><p>指标为所有已测BER=0条件中的最小实际保留单元比例。逐位缺失计入误码，分母固定为原信息位数。最低10%通过表示已测范围到达下边界，不能推出更低比例也可恢复。各档独立报告，不假设BER随保留比例单调变化。</p>'
    document+=table('修改型')+table('零水印')
    document+='<h2>使用范围</h2><p>本结果与随机删除实验分开；它回答固定居中连续窗口还能保留多小的数据片段，而不是随机删除的恢复阈值。SelfID及零水印采用32信息位，其余修改型采用64信息位。原始辅助信息与已有接收端定位规则保持不变，未改变每种方法的重复承载量。CuiXu2020已有原始特征退化证据，零误码结果不代表其鉴别能力。</p><p><a href="逐条件结果.csv">逐条件结果CSV</a>　<a href="最小可恢复数据保留比例.csv">指标汇总CSV</a>　<a href="plot_series.json">绘图原始数据</a>　<a href="verification.json">只读核验</a></p></html>'
    (OUT/'HTRU2_最小可恢复数据保留比例.html').write_text(document)
    dump(OUT/'delivery_verification.json',dict(status='PASS',results=190,methods=19,new_extractions=171,modified_lower_boundary_pass=counts['修改型'],zero_lower_boundary_pass=counts['零水印'],existing_results_changed=False,all_sources=rel(OUT/'run_manifest.json')))
    dump(ROOT/'configs/rp1/htru2_retention_current.json',dict(protocol=rel(CFG),results=rel(OUT/'results.json'),summary=rel(OUT/'minimum_retention.json'),report=rel(OUT/'HTRU2_最小可恢复数据保留比例.html'),status='completed',new_extractions=171,reused_baselines=19))
    print('DELIVERY COMPLETE',counts,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('action',choices=['prepare','validate','run','verify','publish','tests'],nargs='?',default='validate')
    result=globals()[parser.parse_args().action]()
    if result is not None: print(result)
