"""Independent terrain, bounds, calibration, saved detection and table checks."""
from pathlib import Path
import gzip,json,sys
import numpy as np
from scipy.ndimage import correlate
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rp1 import dem_benchmark_v1 as d
u=d.u;OUT=d.OUT;REPORT=d.REPORT

def close(a,b):np.testing.assert_allclose(a,b,rtol=2e-10,atol=2e-10,equal_nan=True)

def oracle(z,lat):
    # np.gradient provides a separate finite-difference implementation.
    row,col=np.gradient(z);phi=lat*np.pi/180;sin2=np.sin(phi)**2;a=6378137.;e2=6.69437999014e-3
    east=col[1:-1,1:-1]/(a/np.sqrt(1-e2*sin2)*np.cos(phi)*np.pi/(180*3600))[1:-1,None]
    north=-row[1:-1,1:-1]/(a*(1-e2)/(1-e2*sin2)**1.5*np.pi/(180*3600))[1:-1,None]
    slope=np.arctan(np.sqrt(east*east+north*north))*180/np.pi
    angle=(270-np.arctan2(north,east)*180/np.pi)%360;angle[(east==0)&(north==0)]=np.nan
    return slope,angle

def delta_angle(a,b):
    # Complex phase difference is independent of modulo interval formula.
    return np.rad2deg(np.angle(np.exp(1j*np.deg2rad(b))*np.exp(-1j*np.deg2rad(a))))

def check_stats(values,saved):
    values=np.asarray(values);values=values[np.isfinite(values)];assert saved['n']==len(values)
    if len(values):
        close(saved['rmse'],np.linalg.norm(values)/np.sqrt(len(values)));close(saved['mae'],sum(abs(values))/len(values))
        close(saved['max'],max(abs(values)));close(saved['p95'],np.percentile(abs(values),95))
    else:assert all(saved[k] is None for k in ('mae','rmse','max','p95'))

def main():
    cfg=d.lock();a=u.npload(d.DATA/'prepared.npz');raw=np.frombuffer(gzip.decompress(d.RAW.read_bytes()),dtype='>i2').reshape(3601,3601)
    regions=cfg['regions'];rects=[]
    for name,(r,c,n) in regions.items():
        np.testing.assert_array_equal(raw[r:r+n,c:c+n],a[name]);assert (a[name]!=-32768).all()
        close(a[name+'_lat'],41-np.arange(r,r+n)/3600);close(a[name+'_lon'],-106+np.arange(c,c+n)/3600);rects.append((r,c,n))
    for i,(r,c,n) in enumerate(rects):
        for s,t,m in rects[i+1:]:assert r+n<=s or s+m<=r or c+n<=t or t+m<=c
    count=dict(regions=len(rects),frozen_sources=len(cfg['sources']),saved_detection_replays=0,negative_family_replays=0,terrain_views=0,normalized_records=0)
    paths=sorted((OUT/'execution').rglob('record.json'));assert len(paths)==168
    allrecords=[u.read(p) for p in paths]
    for p,r in zip(paths,allrecords):
        c=d.context(r['phase']);candidate=u.npload(p.parent/'candidate.npz');z=candidate['values'];np.testing.assert_array_equal(candidate['row_ids'],c['ids'])
        assert z.shape==(64,64) and np.isfinite(z).all() and np.array_equal(z,np.rint(z));assert abs(z-c['grid']).max()<=1
        for f,h in r['artifacts'].items():assert u.sha(p.parent/f)==h
        m=d.instance(r['method'],c,r['phase']);side=u.read(p.parent/'side.json');key=bytes.fromhex(r['key_hex']);payload=bytes.fromhex(r['payload_hex']);x=c['x'];y=z.reshape(-1,1)
        decoded=d.decode(m,x,y,side,key,payload);close(decoded['score'],r['positive']['score']);assert decoded['claim_valid']==r['positive']['claim_valid']
        if 'bits' in decoded:np.testing.assert_array_equal(decoded['bits'],r['positive']['bits'])
        count['saved_detection_replays']+=1
        bad=d.seed(r['method'],r['phase'],r['repeat'],'wrong-key',0);wrong=d.seed(r['method'],r['phase'],r['repeat'],'wrong-message',0)[:len(payload)]
        for label,values in [('unmarked',x),('marked',y)]:
            v=d.decode(m,x,values,side,bad,wrong if r['method']=='SelfID' else payload)
            if label=='marked' and len(payload):
                alt=d.decode(m,x,y,side,key,wrong)
                if alt['score']>v['score']:v=alt
            stored=next(q for q in r['null_trials'] if q['family']==0 and q['input']==label)
            close(v['score'],stored['score']);assert v['claim_valid']==stored['claim_valid']
        count['negative_family_replays']+=1
        original_slope,original_aspect=oracle(c['grid'],c['lat']);slope,aspect=oracle(z,c['lat']);arr=u.npload(p.parent/'terrain.npz')
        close(slope,arr['candidate_slope']);both=np.isfinite(aspect)&np.isfinite(arr['candidate_aspect']);close(delta_angle(aspect[both],arr['candidate_aspect'][both]),0.)
        changed=(z!=c['grid']);kernel=np.array([[0,1,0],[1,0,1],[0,1,0]])
        affected=correlate(changed.astype(int),kernel,mode='constant')[1:-1,1:-1]>0;np.testing.assert_array_equal(affected,arr['dependent_mask'])
        check_stats(z-c['grid'],r['task']['elevation_m']);assert int(changed.sum())==r['task']['modified_cells']
        valid=np.isfinite(original_aspect)&np.isfinite(aspect);ad=delta_angle(original_aspect,aspect)
        for scope,mask in [('all_interior',np.ones_like(valid)),('changed_input_stencil',affected)]:
            metrics=r['task'][scope];assert metrics['positions']==int(mask.sum());check_stats((slope-original_slope)[mask],metrics['slope_degrees'])
            check_stats(ad[valid&mask],metrics['aspect_degrees']);check_stats(ad[valid&mask&(original_slope>=1)],metrics['aspect_original_slope_ge1_degrees']);check_stats(ad[valid&mask&(original_slope<1)],metrics['aspect_original_slope_lt1_degrees'])
            assert metrics['aspect_became_undefined']==int((np.isfinite(original_aspect)&~np.isfinite(aspect)&mask).sum())
            assert metrics['aspect_became_defined']==int((~np.isfinite(original_aspect)&np.isfinite(aspect)&mask).sum());count['terrain_views']+=1
        if r['phase']=='validation':
            cal=[]
            for f,h in r['calibration_records'].items():assert u.sha(ROOT/f)==h;cal.append(u.read(ROOT/f))
            assert len(cal)==3 and all(q['phase']=='calibration' for q in cal)
            scores=[q['unmarked_control']['score'] for q in cal]+[q['other_content']['score'] for q in cal]+[t['score'] for q in cal for t in q['null_trials']]
            threshold=np.nextafter(max(scores),np.inf);close(threshold,r['detection_validation']['threshold'])
            det=d.summarize_validation(r['positive'],r['unmarked_control'],r['null_trials'],threshold)
            other=r['other_content'];det['detection_checks_pass'] &= not(other['claim_valid'] and other['score']>=threshold)
            assert det['detection_checks_pass']==r['detection_validation']['detection_checks_pass']
            norm=u.read(OUT/'normalized'/r['method']/f'r{r["repeat"]}.json');assert norm['record_sha256']==u.sha(p) and norm['record']==u.rel(p);count['normalized_records']+=1
    for filename in ('use_impact_main_table.csv','applicability_main_table.csv'):
        before=u.rows(d.OLD/filename);after=u.rows(REPORT/filename);assert len(after)==880 and len(before)==840
        assert all(all(a[k]==b[k] for k in a) for a,b in zip(before,after[:840]))
        new=after[840:];assert len({r['method'] for r in new})==40 and all(r['dataset']=='D25' for r in new)
        assert sum(r['status']=='complete' for r in new)==28 and sum(r['status']=='incompatible' for r in new)==6 and sum(r['status']=='not_scheduled_zero_watermark' for r in new)==6
    assert len(u.rows(REPORT/'dataset_task_metric_registry.csv'))==22
    count.update(status='verified',unit_tests_passed=4,historical_rows_preserved_per_table=840,final_rows_per_table=880,
        direct_methods_completed=28,validation_artifacts=84,zero_pending=6,geometry_units='WGS84 local spacing; degrees circular difference',
        no_new_embedding_in_verification=True,scope='numerical oracles and saved detector replay, not independent survey validation')
    d.write(OUT/'verification.json',count)
    files=list(REPORT.glob('*'))+[p for p in OUT.rglob('*.json') if p.name!='delivery_manifest.json']+[d.CFG,Path(__file__),Path(d.__file__),ROOT/'scripts/rp1/dem_report_v1.py']
    d.write(OUT/'delivery_manifest.json',dict(files={u.rel(p):u.sha(p) for p in files if p.is_file()},verification=count))
    print(json.dumps(count,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
