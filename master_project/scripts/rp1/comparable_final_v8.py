"""Final additive range comparison, preserving the first frozen selection."""
import comparable_best_v8 as b
import comparable_low_range_v8 as low
import numpy as np
import hashlib,hmac
from concurrent.futures import ProcessPoolExecutor
import argparse
BASE=b.OUT;OUT=BASE/'extended_range';ROOT=b.ROOT

def select():
    OUT.mkdir(exist_ok=True)
    if (OUT/'selection.json').exists():return b.read(OUT/'selection.json')
    old=b.rows(BASE/'daily_all_configurations.csv');table=[]
    for r in old:
        r=dict(r);r['eligible']=r['eligible']=='True';r['worst_label_rate']=float(r['worst_label_rate']);r['source_stage']='original_daily_grid';table.append(r)
    ms={r['point']:r for r in b.read(low.OUT/'mhw_comparison.json')['summary']};ds={r['point']:r for r in b.read(low.OUT/'dhw_comparison.json')['summary']};det=b.daily_detection('rp1_comparable_low_range_v8')
    for p in low.POINTS:
        pid=p['id'];m=ms[pid];d=ds[pid];e=det[pid];upper=b.cp_upper(e['false'],e['n']);mr=m['label_changed_cell_days']/2383124;dr=d['level_changed_cell_days']/1079054
        table.append(dict(branch='rp1_comparable_low_range_v8',point=pid,method=p['method'],method_name=p['method'],positive_hosts=e['positive'],host_count=e['hosts'],validation_false_families=e['false'],complete_detection=e['positive']==9 and not e['original'] and upper<=.05,
            rms_C=m['rms_C'],max_abs_C=m['max_abs_C'],MHW_label_changes=m['label_changed_cell_days'],MHW_label_denominator=2383124,MHW_change_rate=mr,DHW_daily_level_changes=d['level_changed_cell_days'],DHW_level_denominator=1079054,DHW_change_rate=dr,DHW_seven_day_level_changes=d['seven_day_level_changed_cell_days'],
            MHW_membership_status='满足' if mr==0 else '不满足',DHW_level_status='满足' if dr==0 and d['seven_day_level_changed_cell_days']==0 else '不满足',
            **b.metadata(p['method'],p),parameters=b.json.dumps(p,sort_keys=True),eligible=e['positive']==9 and not e['original'] and upper<=.05,original_false_accepts=e['original'],null_families=e['n'],false_families=e['false'],false_upper95=upper,threshold=e['threshold'],side_json_plus_aux_bytes_min=0,side_json_plus_aux_bytes_max=0,worst_label_rate=max(mr,dr),
            new_events=m['new_events'],disappeared_events=m['disappeared_events'],split_events=m['split_events'],merged_events=m['merged_events'],boundary_changed=m['matched_boundary_changed'],event_category_changed=m['matched_category_changed'],DHW_ge4_changes=d['DHW_ge4_changed_cell_days'],DHW_ge8_changes=d['DHW_ge8_changed_cell_days'],source_stage='transferred_weekly_low_ranges'))
    # Compare information bits; report actual embedded code length separately.
    for r in table:
        r['original_cohort']=r['cohort']
        if r['cohort']=='message_64_repeated_128':r['cohort']='message_64'
        r['coded_or_recovered_bits']=240 if r['method']=='QIM' else r['payload_bits']
        r['effective_information_bits']=r['distinct_message_bits']
    groups={}
    for r in table:
        if r['eligible']:groups.setdefault((r['method'],r['cohort']),[]).append(r)
    ss=[]
    for (method,cohort),rr in groups.items():
        chosen=min(rr,key=lambda r:(float(r['worst_label_rate']),float(r['rms_C']),r['point']))
        ss.append(dict(method=method,cohort=cohort,point=chosen['point'],branch=chosen['branch'],tested=len(rr),pareto=sorted(b.nondominated(rr,['MHW_change_rate','DHW_change_rate','rms_C'])),individual_minima={c:min(rr,key=lambda r:(float(r[c]),r['point']))['point'] for c in ['MHW_change_rate','DHW_change_rate','rms_C']}))
    ids={r['point'] for r in ss}
    for r in table:
        r['primary_selected']=r['point'] in ids
        r['cohort_pareto']=r['eligible'] and r['point'] in b.nondominated([s for s in table if s['eligible'] and s['cohort']==r['cohort']],['MHW_change_rate','DHW_change_rate','rms_C'])
    result=dict(created_utc=b.datetime.now(b.timezone.utc).isoformat(),protocol_sha256=b.sha(b.REG),selection_rule=b.read(b.REG)['primary_daily_selection'],original_selection_sha256=b.sha(BASE/'selection.json'),low_range_registry_sha256=b.sha(low.REG),information_bits_amendment_sha256=b.sha(ROOT/'configs/rp1/rp1_comparable_best_v8_information_bits_amendment.json'),
        selections=ss,point_count=len(table),eligible_count=sum(r['eligible'] for r in table),main_64bit_points=[r['point'] for r in ss if r['cohort']=='message_64'],status='EXPLORATORY_EXTENSION_SELECTED_ON_2014_2020',
        timing='After initial2021 results were viewed; new range choices came from existing weekly grid, selection only on2014-2020. Do not call fully independent confirmation.')
    b.savecsv(OUT/'daily_all_configurations.csv',table);b.savecsv(OUT/'daily_selected_2014_2020.csv',[r for r in table if r['primary_selected']]);b.dump(OUT/'selection.json',result)
    print('FINAL profiles',[(r['method'],r['point']) for r in ss],flush=True);return result

def confirm():
    select();b.OUT=OUT;b.confirm()

def init_null():
    global SEL,PAR,X,C,DATES,EX,ROOTKEY,KEY,YS,THRESHOLDS
    s=b.read(OUT/'selection.json');SEL=[r for r in s['selections'] if r['method'] in ['AK','QIM','TabularMark']];assert len(SEL)==3
    PAR={p['id']:p for p in low.POINTS};dates,xx,C=b.load_daily();sl=dates.astype('datetime64[Y]')==np.datetime64('2021');DATES=dates[sl];X=np.ascontiguousarray(xx[sl].T);EX=b.read(b.REF/'extraction.json')
    ROOTKEY=low.w.read_hex_root(ROOT/'keys/watermark_v1.key');KEY=low.w.manifest_key(ROOTKEY,'embed_001');THRESHOLDS={r['point']:float(r['threshold']) for r in b.rows(OUT/'daily_all_configurations.csv')};YS={r['point']:np.ascontiguousarray(b.candidate(r)[sl].T) for r in SEL}

def detectors(key):
    w=low.w;yk=w.derived_key(key,'RP1-daily-v1/year/2021');start=int((DATES[0]-np.datetime64('1982-01-01'))/np.timedelta64(1,'D'));pack=np.rint(X/EX['scale_factor']).astype(np.int16)
    akp=PAR[next(r['point'] for r in SEL if r['method']=='AK')];akstate=w.AK().prepare(pack,yk,w.akcfg(akp,C,start));qm=w.ScalarMethod('QIM').prepare(X.size,yk);bits,aux=qm._maps;counts=np.bincount(bits,minlength=240);rr=[]
    for r in SEL:
        pid=r['point'];p=PAR[pid]
        for host,a in [('Original',X),('marked',YS[pid])]:
            if r['method']=='AK':score=w.ak_score(np.rint(a/EX['scale_factor']).astype(np.int16),akstate,p)['score'];native=True
            elif r['method']=='QIM':
                scores=np.bincount(bits,weights=w.lattice_scores(a.ravel(),p['strength'],2*p['strength']*aux),minlength=240)/counts;dec=low.result(scores);ev=low.evaluate(dec,w.PAYLOAD);score=1-ev['coded_BER'];native=bool(dec['crc_pass'] and ev['payload_recovered'])
            else:score=w.tm.detect(X,a,p['p'],p['nw'],yk,'daily/2021',p['k'])['z'];native=True
            rr.append(dict(point=pid,method=r['method'],host=host,score=float(score),accepted=bool(native and score>=THRESHOLDS[pid])))
    return rr

def null_family(i):
    k=hmac.new(ROOTKEY,f'RP1-comparable-best-v8/null/{i:04d}'.encode(),hashlib.sha256).digest();rr=detectors(k)
    b.dump(OUT/'detection/draws'/f'{i:04d}.json',dict(index=i,key_sha256=hashlib.sha256(k).hexdigest(),checks=rr,any_false_accept=any(r['accepted'] for r in rr)));return i

def nulls():
    init_null();pos=detectors(KEY);assert all(r['accepted']==(r['host']=='marked') for r in pos);b.dump(OUT/'detection/positive.json',pos)
    old=b.read(low.OUT/'detection/summary.json');checks=[]
    for stage,i in [('positive',0)]+[('validation',j) for j in range(3)]:
        key=KEY if stage=='positive' else hmac.new(ROOTKEY,f'RP1-comparable-low-range-v8/{stage}/{i:03d}'.encode(),hashlib.sha256).digest()
        got=detectors(key)
        for g in got:
            prior=next(r for r in old['positive' if stage=='positive' else 'nulls'] if r['stage']==stage and r['key_index']==i and r['year']==2021 and r['point']==g['point'] and r['host']==g['host'])
            assert abs(g['score']-prior['score'])<1e-14 and g['accepted']==prior['accepted'];checks.append(g)
    b.dump(OUT/'detection/equivalence.json',dict(status='PASS',checks=len(checks)))
    todo=[i for i in range(300) if not (OUT/'detection/draws'/f'{i:04d}.json').exists()]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for j,i in enumerate(pool.map(null_family,todo),1):
            if j%50==0:print('final selected fresh nulls',j,'/',len(todo),flush=True)
    mainids=set(b.read(OUT/'selection.json')['main_64bit_points']);kall=0;kmain=0;per={}
    for i in range(300):
        aa=[b.read(BASE/'detection64/draws'/f'{i:04d}.json'),b.read(BASE/'detection64_information/draws'/f'{i:04d}.json'),b.read(OUT/'detection/draws'/f'{i:04d}.json')];assert len({a['key_sha256'] for a in aa})==1
        allchecks=[r for a in aa for r in a['checks']];kall+=any(r['accepted'] for r in allchecks);kmain+=any(r['accepted'] for r in allchecks if r['point'] in mainids)
        for pid in {r['point'] for r in allchecks}:per[pid]=per.get(pid,0)+any(r['accepted'] for r in allchecks if r['point']==pid)
    b.savecsv(OUT/'detection/per_configuration.csv',[dict(point=p,false_families=k,n=300,upper95=b.cp_upper(k,300)) for p,k in per.items()])
    b.dump(OUT/'detection/summary.json',dict(status='COMPLETE',families=300,all_eight_profiles_false_families=int(kall),all_eight_profiles_upper95=b.cp_upper(kall,300),final_64bit_points=sorted(mainids),final_64bit_joint_false_families=int(kmain),final_64bit_joint_upper95=b.cp_upper(kmain,300),final_64bit_target_met=b.cp_upper(kmain,300)<=.01,
        correct_key_Original_rejected=True,conditional_scope='One saved2021 host per profile, Original and wrong-key candidate,300 random key families shared across methods; no general population FPR or multi-embedding-key guarantee.',selection_sha256=b.sha(OUT/'selection.json'),script_sha256=b.sha(__file__)))
    print('FINAL fresh nulls COMPLETE',kall,kmain,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['select','confirm','nulls']);a=ap.parse_args();globals()[a.stage]()
