#!/usr/bin/env python3
"""Frozen-parameter 364-week extension of the nine successful v4 pilot points."""
import argparse
import csv
from datetime import date
from pathlib import Path
import run_method_expansion_v4 as pilot
import numpy as np

m, b, e, sh = pilot.m, pilot.b, pilot.e, pilot.sh
OUT = m.ROOT/'results/rp1_method_science_v4'
REG = m.ROOT/'configs/rp1/rp1_method_science_registry_v4.json'
IDS = ['rcv01','rcv02','rcv03','wgtd01','wgtd02','wgtd03','wgtd04','shehab03','shehab04']


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if REG.exists():
        assert b.sha(REG) == (OUT/'registry.sha256').read_text().strip()
        return
    prior = m.read(pilot.REG)
    pp = [p for p in prior['points'] if p['point_id'] in IDS]
    assert [p['point_id'] for p in pp] == IDS
    assert all(m.read(pilot.OUT/p['point_id']/'result.json')['positive']['accepted'] for p in pp)
    paths = [Path(__file__), Path(pilot.__file__), Path(e.__file__), Path(sh.__file__),
             Path(m.__file__), Path(m.old.__file__), Path(b.__file__), pilot.PROFILE_PATH,
             m.REGISTRY, m.OUT/'Original_reference.json', pilot.REG, pilot.OUT/'manifest.json',
             pilot.OUT/'threshold.json', m.OUT/'final_manifest.json',
             m.ROOT/'results/rp1_baseline_expansion_v3/final_manifest.json']
    b.dump(REG, dict(created_at_utc=m.stamp(), points=pp, eval_indices=[m.START,m.STOP],
        hosts=[[s,s+52] for s in range(m.START,m.STOP,52)],
        source_sha256={str(p.relative_to(m.ROOT)):b.sha(p) for p in paths},
        scope='same seven regions, 27 complete seasons each, all Original complete events and all non-event weeks; DMI continuous comparison',
        old_pilot='First 52 weeks read existing exact candidate and sidecar, never regenerate',
        key_schedule='existing embed_001 and wrong_001; no key reselection',
        context='pilot unchanged; later RCV/WGTD context point_id/block_START_STOP; Shehab fixed subset RNG and absolute-time primary keys',
        threshold=m.read(pilot.OUT/'threshold.json'),
        Shehab_sidecar='one intrinsic T_star fitted during each block embedding as in pilot; blind detector uses frozen block sidecar, never Original',
        detection='every saved/read host positive, Original, wrong-key checks; failed later blocks remain in science tables, no parameter repair',
        FPR='pilot 60 negative key families only; no new-time or multi-embedding-key FPR claim',
        overall_rule='any observed detection/science requirement failure: 不满足; observed checks pass but full extended-period FPR and downstream untested: 证据不足',
        reference='Existing retrospective 1991-2020 Original climatology including evaluation years, unchanged',
        storage='float64 NetCDF, no rounding attack', downstream=False, RP2=False))
    (OUT/'registry.sha256').write_text(b.sha(REG)+'\n')


def verify_sources(reg):
    assert all(b.sha(m.ROOT/p)==s for p,s in reg['source_sha256'].items())


def run():
    prepare(); reg=m.read(REG); verify_sources(reg)
    if (OUT/'verification.json').exists():
        raise RuntimeError('completed experiment immutable')
    root=b.read_hex_root(m.ROOT/'keys/watermark_v1.key')
    key=b.manifest_key(root,'embed_001'); wrong=b.manifest_key(root,'wrong_001')
    profile=m.read(pilot.PROFILE_PATH)['benchmark_fixed']['profiles']['A']
    threshold=reg['threshold']['WGTD_green_fraction']; results=[]
    series={p['point_id']:{r['id']:np.zeros(m.STOP-m.START) for r in m.REGIONS} for p in reg['points']}
    for start,stop in reg['hosts']:
        d=m.old.load_data(start,stop); b.START,b.STOP=start,stop; pilot.START,pilot.STOP=start,stop
        ww={r['id']:m.weights(d,r) for r in m.REGIONS}
        for p in reg['points']:
            pid=p['point_id']; folder=OUT/f'block_{start}_{stop}'/pid; folder.mkdir(parents=True,exist_ok=True)
            reused=start==m.START; context=pid if reused else f'{pid}/block_{start}_{stop}'
            if (folder/'result.json').exists():
                row=m.read(folder/'result.json'); path=m.ROOT/row['file']
                assert b.sha(path)==row['sha256']; saved=b.read_nc(path,d)
            else:
                if reused:
                    old=m.read(pilot.OUT/pid/'result.json'); path=pilot.OUT/pid/'candidate.nc'
                    assert b.sha(path)==old['sha256']; saved=b.read_nc(path,d)
                    side=m.read(pilot.OUT/pid/'sidecar.json'); log=m.read(pilot.OUT/pid/'embedding_log.json')
                else:
                    side={}; log={}
                    if p['method']=='RCV-adapted':
                        y,logs=e.rcv_embed(d['x'],d['idx'],d['times'],key,pilot.CLAIM,p['n_pairs'],p['group_weeks'],context)
                        log=dict(groups=logs,failed_groups=sum(not a['success'] for a in logs),total_groups=len(logs),
                            max_mean_error=max(a['mean_error'] for a in logs),max_variance_error=max(a['variance_error'] for a in logs),
                            max_covariance_error=max(a['covariance_error'] for a in logs))
                    elif p['method']=='WGTD-float-adapted':
                        y=e.wgtd_embed(d['x'],key,p['m'],context)
                    else:
                        ids,pk=pilot.selection(d,key,p['n_selected'])
                        assert pk[:,0].min()>=start and pk[:,0].max()<stop
                        z,side,log=sh.embed(pk,d['x'].ravel()[ids],pilot.SH_CLAIM,key,-p['bound_C'],p['bound_C'],profile)
                        y=d['x'].copy();y.ravel()[ids]=z
                    path=folder/'candidate.nc'; b.write_nc(path,y,d); saved=b.read_nc(path,d)
                    assert np.array_equal(y,saved)
                diff=saved-d['x']; changed=diff!=0
                row=dict(**p,host=[start,stop],context=context,reused_pilot=reused,file=str(path.relative_to(m.ROOT)),sha256=b.sha(path),
                    roundtrip_exact=True,rms_C=float(np.sqrt(np.mean(diff**2))),mae_C=float(np.mean(abs(diff))),max_abs_C=float(abs(diff).max()),
                    changed_cells=int(changed.sum()),changed_fraction=float(changed.mean()),
                    positive=pilot.detect(p,saved,d,key,side,threshold),original=pilot.detect(p,d['x'],d,key,side,threshold),
                    wrong=pilot.detect(p,saved,d,wrong,side,threshold),embedding_failed_groups=log.get('failed_groups'))
                if reused:
                    assert all(row[k]==old[k] for k in ['positive','original','wrong'])
                b.dump(folder/'sidecar.json',side);b.dump(folder/'embedding_log.json',log);b.dump(folder/'result.json',row)
            diff=saved-d['x']; results.append(row)
            for rid,(sel,w) in ww.items():series[pid][rid][start-m.START:stop-m.START]=w@diff[sel]
            print(start,pid,'positive',row['positive']['accepted'],'RMS',row['rms_C'],flush=True)
    b.dump(OUT/'saved_candidates.json',results)
    score(reg,results,series)
    verify_sources(reg)
    b.dump(OUT/'verification.json',dict(status='COMPLETE',files_evaluated=len(results),pilot_reused=9,new_files=54,
        positive_hosts=sum(r['positive']['accepted'] for r in results),
        fixed_negative_false_accepts=sum(r[t]['accepted'] for r in results for t in ['original','wrong']),
        source_hashes_unchanged=True,Original_identity_check='PASS',new_fpr_calibration=False,new_embedding_keys=False,
        downstream=False,RP2=False))
    report()
    b.dump(OUT/'manifest.json',{str(p.relative_to(OUT)):b.sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='manifest.json'})
    print('COMPLETE',m.read(OUT/'verification.json'),flush=True)


def score(reg,results,series):
    reference=m.read(m.OUT/'Original_reference.json'); rrreg=m.read(m.REGISTRY)
    dates=[date.fromisoformat(s) for s in reference['dates']]; weeks=np.array(reference['iso_weeks'])
    rows=[];table=[];dmis=[];changed=[];intervals=[];flat=[]
    for r in m.REGIONS:
        ref=reference['regions'][r['id']]; rr=m.region_metrics(ref,np.array(ref['series']),dates,weeks,rrreg,r)
        assert rr['regional']['regional_anomaly_mae']==rr['seasonal']['seasonal_anomaly_mae']==rr['event']['label_disagreement_count']==0
        assert all(s=='满足' for s in rr['statuses'].values())
    for p in reg['points']:
        pid=p['point_id'];hosts=[a for a in results if a['point_id']==pid];prs=[];anoms={}
        for r in m.REGIONS:
            ref=reference['regions'][r['id']];cs=np.array(ref['series']);cs[m.START:m.STOP]+=series[pid][r['id']]
            rr=dict(point_id=pid,method=p['method'],region=r['id'],**m.region_metrics(ref,cs,dates,weeks,rrreg,r))
            b.dump(OUT/'science'/pid/(r['id']+'.json'),rr);rows.append(rr);prs.append(rr)
            a,s,ev,ec=rr['regional'],rr['seasonal'],rr['event'],rr['event_intervals'];anoms[r['id']]=np.array(a['candidate_anomaly'])
            flat.append(dict(point_id=pid,method=p['method'],region=r['id'],**{k+'_status':v for k,v in rr['statuses'].items()},
                regional_mae_C=a['regional_anomaly_mae'],regional_max_abs_C=a['max_abs_error_C'],regional_bias_C=a['regional_anomaly_bias'],
                seasonal_mae_C=s['seasonal_anomaly_mae'],seasonal_max_abs_C=s['max_abs_season_error_C'],complete_seasons=s['complete_season_count'],
                event_label_changes=ev['label_disagreement_count'],complete_events=ec['complete_original_events'],exact_intervals=ec['exactly_preserved_complete_events']))
            for i,(ol,cl) in enumerate(zip(ev['original_event_labels'],ev['candidate_event_labels'])):
                if ol!=cl:
                    changed.append(dict(point_id=pid,method=p['method'],region=r['id'],date=str(dates[m.START+i]),kind='warm_event_label',
                        original_value_C=ev['rolling_anomaly_original'][i],candidate_value_C=ev['rolling_anomaly_candidate'][i],
                        threshold_C=ev['frozen_threshold'][i],original_margin_C=ev['rolling_anomaly_original'][i]-ev['frozen_threshold'][i],
                        delta_C=ev['rolling_anomaly_candidate'][i]-ev['rolling_anomaly_original'][i],original_label=ol,candidate_label=cl))
            if r['id']=='nino34':
                state=lambda x:1 if x>.5 else (-1 if x<-.5 else 0)
                for i,(o,c) in enumerate(zip(a['original_anomaly'],a['candidate_anomaly'])):
                    if state(o)!=state(c):changed.append(dict(point_id=pid,method=p['method'],region=r['id'],date=str(dates[m.START+i]),kind='weekly_nino34_state',original_value_C=o,candidate_value_C=c,threshold_C=.5 if max(o,c)>0 else -.5,delta_C=c-o,original_label=state(o),candidate_label=state(c)))
            for j,evv in enumerate(ec['events']):
                o=evv['original']; overlaps=evv['candidate_overlaps']
                intervals.append(dict(point_id=pid,method=p['method'],region=r['id'],event_id=j+1,start_date=o['start_date'],end_date=o['end_date'],duration_weeks=o['duration_weeks'],
                    exact_interval=evv['exact_interval'],start_shift_weeks=evv['start_shift_weeks'],end_shift_weeks=evv['end_shift_weeks'],candidate_overlap_count=len(overlaps),missed=not overlaps,split=len(overlaps)>1))
        oa=np.array(reference['regions']['wtio']['anomaly'])[m.START:m.STOP]-np.array(reference['regions']['setio']['anomaly'])[m.START:m.STOP]
        ca=anoms['wtio']-anoms['setio']; err=ca-oa;season=m.sup.seasonal_metrics(oa,ca,dates[m.START:m.STOP])
        dm=dict(point_id=pid,method=p['method'],mae_C=float(np.mean(abs(err))),bias_C=float(np.mean(err)),max_abs_C=float(abs(err).max()),correlation=float(np.corrcoef(oa,ca)[0,1]),
            sign_change_weeks=int(np.sum(np.sign(oa)!=np.sign(ca))),seasonal=season,official_IOD_event_classification=False)
        dm['continuous_status']='满足' if dm['mae_C']<=.05 and abs(dm['bias_C'])<=.05 and dm['correlation']>=.99 and season['seasonal_anomaly_mae']<=.05 and abs(season['seasonal_anomaly_bias'])<=.05 else '不满足'
        dmis.append(dm)
        allstatus=[v for rr in prs for v in rr['statuses'].values()]+[dm['continuous_status']]
        science='不满足' if '不满足' in allstatus else ('证据不足' if '证据不足' in allstatus else '满足')
        positive=sum(h['positive']['accepted'] for h in hosts); negative=sum(h[t]['accepted'] for h in hosts for t in ['original','wrong'])
        checks='满足' if positive==7 and negative==0 else '不满足'
        table.append(dict(point_id=pid,method=p['method'],parameters=str({k:v for k,v in p.items() if k not in ['point_id','method']}),positive_hosts=positive,hosts=7,negative_false_accepts=negative,
            field_rms_min_C=min(h['rms_C'] for h in hosts),field_rms_max_C=max(h['rms_C'] for h in hosts),field_max_abs_C=max(h['max_abs_C'] for h in hosts),
            regional_mae_max_C=max(rr['regional']['regional_anomaly_mae'] for rr in prs),seasonal_mae_max_C=max(rr['seasonal']['seasonal_anomaly_mae'] for rr in prs),
            state_changes=sum(rr['regional'].get('warm_neutral_cold_state_disagreement',0) for rr in prs),event_label_changes=sum(rr['event']['label_disagreement_count'] for rr in prs),
            exact_event_intervals=sum(rr['event_intervals']['exactly_preserved_complete_events'] for rr in prs),complete_events=sum(rr['event_intervals']['complete_original_events'] for rr in prs),
            science_status=science,observed_detection_checks=checks,detection_generalization_status='不满足' if checks=='不满足' else '证据不足',
            status='不满足' if science=='不满足' or checks=='不满足' else '证据不足',downstream_status='未评价'))
    b.dump(OUT/'scientific_summary.json',dict(rows=rows,table=table,DMI=dmis,weeks=364,regions=7,complete_seasons_per_region=27,RP2=False))
    for name,data in [('parameter_results',table),('regional_results',flat),('changed_labels',changed),('event_interval_results',intervals)]:write_csv(OUT/(name+'.csv'),data)


def report():
    summary=m.read(OUT/'scientific_summary.json');table=summary['table'];v=m.read(OUT/'verification.json')
    lines=['# RP1 新增方法的七区域科学评价 v4.0','',
        '固定上一轮 9 个可检测参数点，完成连续 364 周（7 个 52 周块）、7 个区域、每区域 27 个完整季节的评价。首块直接复用旧候选，后六块保持算法、参数和嵌入密钥；旧结果未改。RP2 未推进。','',
        f'63 个候选块中 {v["positive_hosts"]} 个正常保存、读回后检出；Original/固定错误密钥对照误接受 {v["fixed_negative_false_accepts"]} 次。下表科学判断独立于检测结果保留，不能将未检出的参数块隐去。','',
        '| 参数 | 检出块/7 | 场 RMS 范围 °C | 最大单值修改 °C | 区域 MAE 最大 °C | 季节 MAE 最大 °C | 状态改变 | 事件标签改变 | 完整事件区间保持/48 | 科学评价 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for a in table:
        lines.append(f'| {a["point_id"]} | {a["positive_hosts"]} | {a["field_rms_min_C"]:.6g}–{a["field_rms_max_C"]:.6g} | {a["field_max_abs_C"]:.6g} | {a["regional_mae_max_C"]:.6g} | {a["seasonal_mae_max_C"]:.6g} | {a["state_changes"]} | {a["event_label_changes"]} | {a["exact_event_intervals"]}/{a["complete_events"]} | {a["science_status"]} |')
    lines += ['', '科学评价沿用旧实验的 Original 参考、0.05°C 区域/季节容差、相关系数及事件要求，并补齐西减东 DMI 连续比较。0.05°C 是本研究比较容差，不是机构发布的科学水印安全上限。暖异常是周尺度四周滑动平均超过 Original 季节 q90，不是日尺度海洋热浪；Niño3.4 的 ±0.5°C 周状态也不是官方 ENSO 判定。48 个完整区域片段含时间和区域重叠，不是独立重复样本。','',
        '科学评价中的“满足”只覆盖这里已测的区域、完整季节、事件与 DMI。全部 RP1 要求仍需下游任务评价。上一轮 60 组负例校准/验证仅适用于首个固定候选及密钥，本轮后续时间仅复查固定 Original 和 wrong_001，不给出覆盖全时间段的新误报率上界。因此全部观察检查通过时，完整研究结论仍标为“证据不足”；已观察到要求失败则标为“不满足”。','',
        'RCV 保持的是局部分组均值、方差及与参考序列协方差，并不保证每一周或每个科学事件不变。Shehab 每块按原算法在嵌入时生成 T_star 并固定保存，检测时只读取该辅助文件；这属于算法原有的数据适配，不是看到科学结果后调参。','',
        '## 结果文件','',
        '- 参数结果：`results/rp1_method_science_v4/parameter_results.csv`',
        '- 七区域指标：`results/rp1_method_science_v4/regional_results.csv`',
        '- 每条状态与事件标签改变：`results/rp1_method_science_v4/changed_labels.csv`',
        '- 完整事件起止比较：`results/rp1_method_science_v4/event_interval_results.csv`',
        '- 每块检测及文件哈希：`results/rp1_method_science_v4/saved_candidates.json`','',
        '执行脚本包含 Original 自比较零误差检查、首块检测与旧结果完全一致检查、每块浮点读写一致检查、Shehab 绝对时间主键范围检查及冻结来源哈希检查。报告与代码由 AI 辅助生成；科学结论限定在已运行的结果。']
    (m.ROOT/'docs/RP1_Method_Science_Results_v4.0.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','run']);args=parser.parse_args()
    prepare() if args.stage=='prepare' else run()
