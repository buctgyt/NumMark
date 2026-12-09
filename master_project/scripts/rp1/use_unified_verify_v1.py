"""Independent terrain oracle, saved detectors/certificates, source-row integrity."""
from pathlib import Path
import gzip,json,sys
from collections import Counter
import numpy as np
from scipy.ndimage import correlate
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import dem_transfer_v1 as w,dem_benchmark_v1 as d,evaluation_revision_v1 as u
from scripts.rp1.dem_verify_v1 import oracle,delta_angle,check_stats,close
from scripts.rp1.use_unified_report_v1 import parsed
OUT,REPORT=w.OUT,w.REPORT

def same(a,b):
    assert u.js(a)==u.js(b),(a,b)

def main():
    cfg=w.lock();count=dict(frozen_sources=len(cfg['sources']),regions_checked=0,direct_detection_replays=0,direct_negative_families_replayed=0,terrain_views=0,
        zero_registrations_checked=0,zero_wrong_family_replays=0,zero_content_checks=0,source_rows_checked=0)
    # Independent native crop/coordinate checks and physical non-overlap.
    assert set(w.TILES).isdisjoint({'N40W106'})
    for tile,(north,west) in w.TILES.items():
        raw=np.frombuffer(gzip.decompress((w.RAW/(tile+'.hgt.gz')).read_bytes()),dtype='>i2').reshape(3601,3601);a=u.npload(w.DATA/(tile+'.npz'))
        for phase,(r,c,n) in w.REGIONS.items():
            np.testing.assert_array_equal(a[phase],raw[r:r+n,c:c+n]);assert (a[phase]!=-32768).all()
            close(a[phase+'_lat'],north-np.arange(r,r+n)/3600);close(a[phase+'_lon'],west+np.arange(c,c+n)/3600);count['regions_checked']+=1
        rr=list(w.REGIONS.values());assert rr[0][0]+64<=rr[1][0]
    paths=sorted((OUT/'dem_transfer').rglob('record.json'));assert len(paths)==18
    for p in paths:
        r=u.read(p);c=w.context(r['tile']);x=c['x'];arr=u.npload(p.parent/'candidate.npz');z=arr['values'];y=z.reshape(-1,1)
        np.testing.assert_array_equal(arr['row_ids'],c['ids']);assert z.shape==(64,64) and np.isfinite(z).all() and np.array_equal(z,np.rint(z)) and abs(z-c['grid']).max()<=1
        for f,h in r['artifacts'].items():assert u.sha(p.parent/f)==h
        old=u.read(ROOT/r['old_record']);assert u.sha(ROOT/r['old_record'])==r['old_record_sha256'];same(r['parameters'],old['parameters'])
        assert r['key_hex']==old['key_hex'] and r['payload_hex']==old['payload_hex'] and r['detection_validation']['threshold']==old['detection_validation']['threshold']
        # Threshold also recomputed from original calibration ONLY.
        cal=[u.read(d.OUT/'execution'/r['method']/'calibration'/f'r{k}'/'record.json') for k in range(3)]
        scores=[q['unmarked_control']['score'] for q in cal]+[q['other_content']['score'] for q in cal]+[a['score'] for q in cal for a in q['null_trials']]
        assert r['detection_validation']['threshold']==float(np.nextafter(max(scores),np.inf))
        m=d.instance(r['method'],c,'validation');key=bytes.fromhex(r['key_hex']);payload=bytes.fromhex(r['payload_hex']);side=u.read(p.parent/'side.json')
        for values,field in [(y,'positive'),(x,'unmarked_control'),(c['other'],'other_content')]:same(d.clean(d.decode(m,x,values,side,key,payload)),r[field])
        count['direct_detection_replays']+=1
        for i in range(59):
            bad=d.seed(r['method'],'validation',r['repeat'],'wrong-key',i);wrong=d.seed(r['method'],'validation',r['repeat'],'wrong-message',i)[:len(payload)]
            for label,values in [('unmarked',x),('marked',y)]:
                v=d.decode(m,x,values,side,bad,payload)
                if label=='marked':
                    alt=d.decode(m,x,y,side,key,wrong)
                    if alt['score']>v['score']:v=alt
                saved=next(q for q in r['null_trials'] if q['family']==i and q['input']==label);close(v['score'],saved['score']);assert v['claim_valid']==saved['claim_valid']
            count['direct_negative_families_replayed']+=1
        det=d.summarize_validation(r['positive'],r['unmarked_control'],r['null_trials'],r['detection_validation']['threshold'])
        det['detection_checks_pass'] &= not(r['other_content']['claim_valid'] and r['other_content']['score']>=det['threshold'])
        assert det['detection_checks_pass']==r['detection_validation']['detection_checks_pass']
        a0,b0=oracle(c['grid'],c['lat']);a1,b1=oracle(z,c['lat']);saved=u.npload(p.parent/'terrain.npz');close(a1,saved['candidate_slope'])
        both=np.isfinite(b1)&np.isfinite(saved['candidate_aspect']);close(delta_angle(b1[both],saved['candidate_aspect'][both]),0.)
        np.testing.assert_array_equal(np.isfinite(b1),np.isfinite(saved['candidate_aspect']))
        changed=z!=c['grid'];dependent=correlate(changed.astype(int),np.array([[0,1,0],[1,0,1],[0,1,0]]),mode='constant')[1:-1,1:-1]>0
        np.testing.assert_array_equal(dependent,saved['dependent_mask']);check_stats(z-c['grid'],r['task']['elevation_m']);assert r['task']['modified_cells']==int(changed.sum())
        both=np.isfinite(b0)&np.isfinite(b1);angles=delta_angle(b0,b1)
        for name,mask in [('all_interior',np.ones_like(both)),('changed_input_stencil',dependent)]:
            t=r['task'][name];check_stats((a1-a0)[mask],t['slope_degrees']);check_stats(angles[both&mask],t['aspect_degrees'])
            check_stats(angles[both&mask&(a0>=1)],t['aspect_original_slope_ge1_degrees']);check_stats(angles[both&mask&(a0<1)],t['aspect_original_slope_lt1_degrees'])
            for label,actual in [('original_flat',~np.isfinite(b0)),('candidate_flat',~np.isfinite(b1)),('aspect_became_defined',~np.isfinite(b0)&np.isfinite(b1)),('aspect_became_undefined',np.isfinite(b0)&~np.isfinite(b1))]:assert t[label]==int((actual&mask).sum())
            count['terrain_views']+=1
    paths=sorted((OUT/'zero').rglob('record.json'));assert len(paths)==24
    for p in paths:
        r=u.read(p);name=r['method'];x,other,ids,columns=w.zinput(name,r['phase']);cert=u.read(p.parent/'certificate.json');key=bytes.fromhex(r['key_hex']);payload=np.array(r['payload_bits'],np.uint8)
        assert r['modified_cells']==0 and r['zero_robustness'] is False and w.za.content_hash(x,ids)==r['data_hash']
        for f,h in r['artifacts'].items():assert u.sha(p.parent/f)==h
        seal=cert['certificate_sha256']
        verify=lambda a,k=key,pay=payload,ce=cert:w.zverify(name,a,ids,columns,k,pay,ce,seal)
        same(d.clean(verify(x)),r['same']);same(d.clean(verify(other)),r['other']);count['zero_content_checks']+=2
        negs=u.npload(p.parent/'diagnostic_inputs.npz')
        for i,saved in enumerate(r['length_matched']):
            neg=negs[f'matched{i}'];donor=negs[f'donors{i}'];assert (neg!=x).any()
            assert all(len(format(float(a),'.17g'))==len(format(float(b),'.17g')) for a,b in zip(x.flat,neg.flat))
            for row,col in zip(*np.nonzero(donor>=0)):assert neg[row,col]==other[donor[row,col],col]
            np.testing.assert_array_equal(neg[donor<0],x[donor<0]);same(d.clean(verify(neg)),saved['result']);count['zero_content_checks']+=1
        changed=x.copy();changed[0,0]+=1;same(d.clean(verify(changed)),r['one_cell']);same(d.clean(verify(x[::-1].copy())),r['permuted_values_fixed_ids']);count['zero_content_checks']+=2
        forged=dict(cert,owner='forged-owner');forged['certificate_sha256']=w.za.hash_json({k:v for k,v in forged.items() if k!='certificate_sha256'})
        same(d.clean(verify(x,ce=forged)),r['tampered_certificate']);assert not r['tampered_certificate']['certificate_valid']
        scored=name in (w.zb.CX,w.zr.NAME)
        for trial in r['null_trials']:
            i=trial['family'];wk=verify(x,k=w.seed(name,r['phase'],r['repeat'],'wrong-key',i));same(d.clean(wk),trial['wrong_key'])
            if scored:
                wrong=np.unpackbits(np.frombuffer(w.seed(name,r['phase'],r['repeat'],'wrong-message',i)[:4],np.uint8));wm=verify(x,pay=wrong);same(d.clean(wm),trial['wrong_message']);close(trial['score'],max(wk['score'],wm['score']))
            else:assert trial['score']==float(wk['accepted'])
            count['zero_wrong_family_replays']+=1
        if r['phase']=='validation':
            threshold=1.
            if scored:
                cal=[u.read(OUT/'zero'/name/'calibration'/f'r{k}'/'record.json') for k in range(3)]
                allscores=[a['other']['score'] for a in cal]+[q['score'] for a in cal for q in a['null_trials']]+[q['result']['score'] for a in cal for q in a['length_matched']]
                threshold=float(np.nextafter(max(allscores),np.inf))
            assert threshold==r['validation']['threshold']
            accept=lambda a:bool(a['score']>=threshold) if scored else bool(a['accepted'])
            v=r['validation'];assert v['self_accepted']==accept(r['same']) and v['other_accepted']==accept(r['other'])
            assert v['length_matched_accepted']==[accept(a['result']) for a in r['length_matched']]
            false=sum(q['score']>=threshold for q in r['null_trials']);assert false==v['wrong_families_accepted']
            expected=accept(r['same']) and not accept(r['other']) and not any(v['length_matched_accepted']) and (w.upper_binomial(false,len(r['null_trials']))<=.05 if scored else false==0)
            assert expected==v['basic_checks_pass']
        count['zero_registrations_checked']+=1
    # Check every integrated source row (including grouped3repeat image methods).
    sources=u.read(OUT/'integration_sources.json')['sources']
    for p,h in sources.items():assert u.sha(ROOT/p)==h,p
    cache={};rows=u.rows(REPORT/'unified_evaluation_main_table.csv');assert len(rows)==971
    for row in rows:
        src=row['source_table']
        if src not in cache:
            assert u.sha(ROOT/src)==row['source_sha256'];cache[src]=u.rows(ROOT/src)
        n=u.parse(row['source_csv_line']);saved=u.parse(row['source_row'])
        if isinstance(n,list):
            original=[parsed(cache[src][line-2]) for line in n];same(saved['paired_results'],original)
        else:same(saved,parsed(cache[src][n-2]))
        count['source_rows_checked']+=1
    assert len({r['evidence_id'] for r in rows})==971
    for file in ('use_impact_main_table.csv','applicability_main_table.csv'):
        before=u.rows(d.REPORT/file);after=u.rows(REPORT/file);assert len(before)==len(after)==880
        preserved=0
        for a,b in zip(before,after):
            assert (a['dataset'],a['method'])==(b['dataset'],b['method'])
            if a['dataset']=='D25' and a['group']=='zero_watermark':assert b['status'] in ('evaluated_including_failures','encoding_degenerate')
            else:assert all(a[k]==b[k] for k in a);preserved+=1
        assert preserved==874
    master=u.rows(REPORT/'use_impact_main_table.csv');zero=[r for r in master if r['group']=='zero_watermark'];direct=[r for r in master if r['group']!='zero_watermark']
    assert len(zero)==132 and len(direct)==748 and sum(bool(r['records']) for r in direct)==618
    assert len(u.rows(REPORT/'dataset_evaluation_overview.csv'))==22
    counts=Counter(r['status'] for r in zero)
    count.update(status='verified',source_hashes=len(sources),master_rows=880,historical_rows_preserved_per_table=874,zero_status_counts=dict(counts),
        input_datasets=22,method_count=40,new_embeddings=18,zero_registrations=24,no_new_embedding_during_verification=True,
        limits='deterministic replay and independent numerical formulas; not independent geographic population inference')
    w.write(OUT/'verification.json',count)
    files=list(REPORT.glob('*'))+[p for p in OUT.rglob('*') if p.is_file() and p.name!='delivery_manifest.json']+list(w.CFG.parent.glob('*'))+list(w.DATA.glob('*'))+list(w.RAW.glob('*'))
    files += [Path(__file__),Path(w.__file__),ROOT/'scripts/rp1/use_unified_report_v1.py']
    w.write(OUT/'delivery_manifest.json',dict(files={u.rel(p):u.sha(p) for p in files},verification=count))
    print(json.dumps(count,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
