#!/usr/bin/env python3
"""Additive RP1 baseline experiment; never alters the existing 64-point study."""
import argparse
import csv
import hashlib
import hmac
from datetime import date
from pathlib import Path
import expand_regions_events_v3 as m
import tabularmark_v3 as tm
import numpy as np
b=m.b
OUT=m.ROOT/'results/rp1_baseline_expansion_v3/tabularmark'
REG=m.ROOT/'configs/rp1/rp1_tabularmark_registry_v3.json'


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if REG.exists():
        assert b.sha(REG)==(OUT/'registry.sha256').read_text().strip()
        return
    pairs=[(p,300) for p in [.0001,.0003,.001,.003,.01,.03,.1]]+[(.01,n) for n in [100,200,400,500]]
    pp=[dict(point_id=f'tm{i:03d}',p_C=p,n_w=n,k=500) for i,(p,n) in enumerate(pairs,1)]
    sources=OUT.parent/'sources'
    b.dump(REG,dict(created_at_utc=m.stamp(),method='TabularMark-OISST-aligned',points=pp,
        paper='https://haochengxia.com/publication/ccs24-TabularMark.pdf',
        author_commit=m.read(sources/'tabularmark_commit.json')['sha'],
        author_script_sha256=b.sha(sources/'author_watermark_synthetic.py'),
        method_source_sha256=b.sha(Path(tm.__file__)),runner_sha256=b.sha(Path(__file__)),
        author_difference='copy Original once before key-cell loop; RandomState sampling retained; coordinate alignment replaces multi-attribute MSB matching',
        host='52 consecutive weeks x 44219 ocean cells; C-order ocean-cell then time',
        hosts=[[s,s+52] for s in range(m.START,m.STOP,52)],normal_storage='float64 NetCDF, no quantization',
        detection='Original required, native presence test; no message capacity or BER',
        key_schedule='embed_001/wrong_001 from existing manifest; negative keys HMAC-SHA256(root, tabularmark_phase_draw); schedule HMAC first32bits(key, method and absolute block context); RandomState',
        initial_z_threshold=4.0,native_paper_threshold=1.96,
        calibration='pilot host; 20 disjoint wrong keys; max(4,nextafter(max Original/wrong z,+inf)); no key reselection',
        validation='60 fresh wrong keys on pilot; family outcome=any false acceptance across 11 points and Original/watermarked hosts; conditional on fixed marked data',
        scientific_reference_sha256=b.sha(m.OUT/'Original_reference.json'),regional_registry_sha256=b.sha(m.REGISTRY),
        evaluation='same 364 weeks, seven regions, all complete events, all non-events, 27 complete seasons; same fixed tolerances',
        downstream='not run in this extension',RP2=False))
    (OUT/'registry.sha256').write_text(b.sha(REG)+'\n')
    # Capture existing summary files. Their full prior manifests remain authoritative.
    paths=[m.REGISTRY,m.OUT/'final_manifest.json',m.OUT/'final_verification.json',m.OUT/'scientific_summary.json',b.ROOT/'docs/RP1_Baselines_and_Parameter_Ranges_v3.0.md']
    b.dump(OUT/'prior_hashes.json',{str(p.relative_to(m.ROOT)):b.sha(p) for p in paths})


def run():
    prepare();reg=m.read(REG)
    assert b.sha(Path(tm.__file__))==reg['method_source_sha256']
    assert b.sha(Path(__file__))==reg['runner_sha256']
    assert b.sha(m.OUT/'Original_reference.json')==reg['scientific_reference_sha256']
    root=b.read_hex_root(m.ROOT/'keys/watermark_v1.key');key=b.manifest_key(root,'embed_001')
    pp=reg['points'];results=[];series={p['point_id']:{r['id']:np.zeros(364) for r in m.REGIONS} for p in pp}
    threshold=4.;validation=[];calibration=[]
    for start,stop in reg['hosts']:
        d=m.old.load_data(start,stop);b.START,b.STOP=start,stop
        ctx=f'TabularMark:host:{start}:{stop}'
        ww={r['id']:m.weights(d,r) for r in m.REGIONS};candidates=[]
        for p in pp:
            folder=OUT/f'block_{start}_{stop}'/p['point_id'];folder.mkdir(parents=True,exist_ok=True)
            z=tm.embed(d['x'],p['p_C'],p['n_w'],key,ctx)
            path=folder/'candidate.nc';b.write_nc(path,z,d);saved=b.read_nc(path,d)
            assert np.array_equal(z,saved)
            diff=saved-d['x'];assert np.count_nonzero(diff)==p['n_w']
            det=lambda x,k:tm.detect(d['x'],x,p['p_C'],p['n_w'],k,ctx,threshold=threshold)
            row=dict(**p,host=[start,stop],file=str(path.relative_to(m.ROOT)),sha256=b.sha(path),roundtrip_exact=True,
                modified_cells=int(np.count_nonzero(diff)),total_cells=int(diff.size),fraction=p['n_w']/diff.size,
                rms_C=float(np.sqrt(np.mean(diff**2))),mae_C=float(np.mean(abs(diff))),max_abs_C=float(abs(diff).max()),
                positive=det(saved,key),original=det(d['x'],key),wrong=det(saved,b.manifest_key(root,'wrong_001')))
            results.append(row);candidates.append(saved)
            for rid,(sel,w) in ww.items():series[p['point_id']][rid][start-m.START:stop-m.START]=w@diff[sel]
        if start==m.START:
            for phase,n in [('calibration',20),('validation',60)]:
                rows=[]
                for i in range(n):
                    kk=hmac.new(root,f'tabularmark_{phase}_{i:03d}'.encode(),hashlib.sha256).digest();draw=[]
                    for p,z in zip(pp,candidates):
                        for label,x in [('Original',d['x']),('wrong_key',z)]:
                            draw.append(dict(point_id=p['point_id'],kind=label,**tm.detect(d['x'],x,p['p_C'],p['n_w'],kk,ctx,threshold=threshold)))
                    rows.append(dict(draw=i,any_false_accept=any(a['accepted'] for a in draw),any_native_false_accept=any(a['native_1_96_accepted'] for a in draw),checks=draw))
                if phase=='calibration':
                    calibration=rows;threshold=max(4.,float(np.nextafter(max(c['z'] for row in rows for c in row['checks']),np.inf)))
                    b.dump(OUT/'threshold.json',dict(z=threshold,rule=reg['calibration'],calibration_draws=20))
                    for row in results:
                        for name in ['positive','original','wrong']:
                            a=row[name];a['threshold']=threshold;a['accepted']=a['z']>=threshold
                else:validation=rows
                print(phase,'done',n,'draws; threshold',threshold,flush=True)
        for row in results[-len(pp):]:
            b.dump(OUT/f'block_{start}_{stop}'/row['point_id']/'result.json',row)
        print('block complete',start,stop,flush=True)
    b.dump(OUT/'calibration.json',calibration);b.dump(OUT/'validation.json',validation)
    b.dump(OUT/'saved_candidates.json',results)
    reference=m.read(m.OUT/'Original_reference.json');regional_reg=m.read(m.REGISTRY)
    dates=[date.fromisoformat(s) for s in reference['dates']];weeks=np.array(reference['iso_weeks']);rows=[];table=[]
    fpr_count=sum(r['any_false_accept'] for r in validation)
    from scipy.stats import beta
    upper=float(beta.ppf(.95,fpr_count+1,60-fpr_count)) if fpr_count<60 else 1.
    for p in pp:
        point_rows=[];hosts=[a for a in results if a['point_id']==p['point_id']]
        for r in m.REGIONS:
            ref=reference['regions'][r['id']];cs=np.array(ref['series']);cs[m.START:m.STOP]+=series[p['point_id']][r['id']]
            rr=dict(point_id=p['point_id'],region=r['id'],**m.region_metrics(ref,cs,dates,weeks,regional_reg,r))
            rows.append(rr);point_rows.append(rr);b.dump(OUT/'science'/p['point_id']/(r['id']+'.json'),rr)
        positive=all(h['positive']['accepted'] for h in hosts)
        controls=not any(h[t]['accepted'] for h in hosts for t in ['original','wrong'])
        science=all(s=='满足' for rr in point_rows for s in rr['statuses'].values())
        table.append(dict(**p,positive_hosts=sum(h['positive']['accepted'] for h in hosts),hosts=7,
            field_rms_min_C=min(h['rms_C'] for h in hosts),field_rms_max_C=max(h['rms_C'] for h in hosts),
            max_abs_C=max(h['max_abs_C'] for h in hosts),
            regional_mae_max_C=max(rr['regional']['regional_anomaly_mae'] for rr in point_rows),
            seasonal_mae_max_C=max(rr['seasonal']['seasonal_anomaly_mae'] for rr in point_rows),
            state_changes=sum(rr['regional'].get('warm_neutral_cold_state_disagreement',0) for rr in point_rows),
            event_label_changes=sum(rr['event']['label_disagreement_count'] for rr in point_rows),
            exact_intervals=sum(rr['event_intervals']['exactly_preserved_complete_events'] for rr in point_rows),
            scientific_status='满足' if science else '不满足',
            detection_status='满足' if positive and controls and upper<=.05 else '证据不足',downstream_status='未评价'))
    b.dump(OUT/'scientific_summary.json',dict(rows=rows,table=table,RP2=False))
    with (OUT/'parameter_results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    prior=m.read(OUT/'prior_hashes.json');assert all(b.sha(m.ROOT/p)==s for p,s in prior.items())
    b.dump(OUT/'verification.json',dict(status='PASS',candidate_count=len(results),positive_count=sum(r['positive']['accepted'] for r in results),
        fixed_negative_false_accepts=sum(r[n]['accepted'] for r in results for n in ['original','wrong']),
        validation_family_false_accepts=fpr_count,validation_draws=60,conditional_family_fpr_upper95=upper,
        native_validation_family_false_accepts=sum(r['any_native_false_accept'] for r in validation),
        prior_summaries_unchanged=True,scope='conditional pilot negative-key FPR; extension hosts fixed spot checks only; not new embedding-key replication'))
    print('COMPLETE',m.read(OUT/'verification.json'),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','run']);a=ap.parse_args()
    prepare() if a.stage=='prepare' else run()
