"""Independent direct-window checks of all saved event-label outputs."""
import numpy as np
import event_state_coverage_v2 as c
m, b, prior, ROOT, OUT = c.m, c.b, c.prior, c.ROOT, c.OUT


def windows(v, threshold, length):
    sign = np.where(v >= threshold, 1, np.where(v <= -threshold, -1, 0))
    labels = np.zeros(len(v),int); confirmed = labels.copy()
    for end in range(length-1,len(v)):
        w = sign[end-length+1:end+1]
        if w[0] and np.all(w==w[0]):
            labels[end-length+1:end+1] = w[0]; confirmed[end] = w[0]
    return labels, confirmed


def run():
    cfg, done = prior.read(c.REG), prior.read(OUT/'completion.json')
    assert done['config_sha256']==b.sha(c.REG) and cfg['script_sha256']==b.sha(c.__file__)
    for p,h in cfg['inputs'].items(): assert b.sha(ROOT/p)==h,p
    for p,h in done['outputs'].items(): assert b.sha(OUT/p)==h,p
    ref = prior.read(prior.OUT/'Original_reference.json'); weeks = np.array(ref['iso_weeks'])
    grid,rel = np.load(m.OUT/'grid_reference.npz'), np.load(m.OUT/'relative_reference.npz')
    ds = {a:prior.old.load_data(a,a+52) for a in range(c.START,c.STOP,52)}
    history = prior.old.load_data(c.START-3,c.START)['x'].T
    fixed = grid['climatology'][weeks[c.START-3:c.STOP]-1]; threshold = grid['threshold'][weeks[c.START:c.STOP]-1]
    original=np.concatenate([ds[a]['x'].T for a in ds])
    original_roll=np.lib.stride_tricks.sliding_window_view(np.concatenate([history,original])-fixed,4,axis=0).mean(axis=-1)
    margin=original_roll-threshold
    checks=[];boundary_rows=[];examples=[]
    for p in cfg['points']:
        pid=p['point_id']; y=c.load_candidate(p,ds); saved=np.load(OUT/f'{pid}.npz')
        a=np.concatenate([history,y])-fixed
        direct_values=np.lib.stride_tricks.sliding_window_view(a,4,axis=0).mean(axis=-1)
        direct=direct_values>threshold
        np.testing.assert_array_equal(direct,saved['grid_labels'])
        mean=rel['monthly']+saved['monthly_delta']-rel['climatology'][np.array([int(v[5:])-1 for v in rel['months']])]
        rv=np.array([((mean[i:i+3,0]-mean[i:i+3,1]).mean())*float(rel['scale']) for i in range(len(mean)-2)])
        np.testing.assert_allclose(rv,saved['relative'],atol=1e-13,rtol=0)
        for vals,t,n,key1,key2 in [(rv,.5,5,'relative_labels','relative_confirmed'),(saved['DMI'],.4,8,'IOD_labels','IOD_confirmed')]:
            l,co=windows(vals,t,n);np.testing.assert_array_equal(l,saved[key1]);np.testing.assert_array_equal(co,saved[key2])
        for r in prior.REGIONS:
            # Saved regional averages must correspond to the SAME candidates used here.
            sel,w=prior.weights(ds[c.START],r)
            ori=np.concatenate([ds[a]['x'][sel] for a in ds],axis=1)
            old=prior.read(ROOT/p['science_dir']/(r['id']+'.json'))['regional']
            dd=w@(y[:,sel].T-ori)
            np.testing.assert_allclose(np.array(old['candidate_regional_series'])-np.array(old['original_regional_series']),dd,atol=5e-14,rtol=0)
        old_grid=m.OUT/f'{pid}_grid.npz'
        if old_grid.exists():
            np.testing.assert_array_equal(direct,np.load(old_grid)['labels'])
            old_rel=np.load(m.OUT/f'{pid}_relative.npz')
            np.testing.assert_array_equal(saved['relative_labels'],old_rel['labels'])
            np.testing.assert_array_equal(saved['relative_confirmed'],old_rel['confirmed'])
        rows=prior.read(OUT/'points'/f'{pid}.json')['results']
        r=next(r for r in rows if r['task']=='grid_weekly_warm' and r['region']=='global' and r['subset']=='all')
        a,z=grid['labels'],direct
        assert r['changes']==int(np.sum(a!=z))
        assert r['false_event_samples']==int(np.sum(~a&z))
        assert r['missed_event_samples']==int(np.sum(a&~z))
        assert r['changes']==r['false_event_samples']+r['missed_event_samples']
        changed=direct!=grid['labels']
        touched=np.lib.stride_tricks.sliding_window_view(np.concatenate([np.zeros_like(history,dtype=bool),y!=original]),4,axis=0).any(axis=-1)
        assert not np.any(changed&~touched)
        boundary_rows.append(dict(point=pid,method=p['method'],changes=int(changed.sum()),original_exact_threshold_changed=int(np.sum(changed&(margin==0))),original_within_1e_12_C_changed=int(np.sum(changed&(abs(margin)<=1e-12))),unchanged_local_input_label_changes=0))
        for kind,mask in [('false_event',~grid['labels']&direct),('missed_event',grid['labels']&~direct)]:
            positions=np.argwhere(mask)
            if len(positions):
                t,j=positions[0];first=max(0,int(t)-3)
                examples.append(dict(point=pid,method=p['method'],kind=kind,date=ref['dates'][c.START+int(t)],lat=float(grid['lat'][j]),lon=float(grid['lon'][j]),original_threshold_margin_C=float(margin[t,j]),candidate_threshold_margin_C=float(direct_values[t,j]-threshold[t,j]),max_SST_change_in_window_C=float(abs(y[first:t+1,j]-original[first:t+1,j]).max())))
        checks.append(dict(point=pid,all_grid_labels_match=True,independent_persistence_matches=True,regional_files_match_saved_SST=True,previous_nine_match=old_grid.exists()))
        print(pid,'PASS',flush=True)
    for t,n in [(.4,8),(.5,5)]:
        for sign in [-1,1]:
            for length in [n-1,n,n+1]:
                v=np.array([0]+[sign*t]*length+[0]);a,z=windows(v,t,n)
                assert np.count_nonzero(a)==(length if length>=n else 0)
                assert np.count_nonzero(z)==max(0,length-n+1)
                aa,zz,_=m.sustained_dmi(v,t,n)
                np.testing.assert_array_equal(a,aa);np.testing.assert_array_equal(z,zz)
    m.savecsv(OUT/'grid_threshold_boundary_counts.csv',boundary_rows)
    m.dump(OUT/'grid_change_examples.json',examples)
    m.dump(OUT/'verification.json',dict(status='PASS',checks=checks,
        points=len(checks),grid_labels_per_point=int(grid['labels'].size),
        candidate_files_rechecked=sum(len(p['sources']) for p in cfg['points']),
        frozen_input_hashes_match=True,output_hashes_match=True,persistence_boundary_tests=True,
        verifier_sha256=b.sha(__file__),scope='Direct SST labels for every point, independent persistence windows, all seven archived regional series, nine prior event outputs. No new detection/FPR claim.'))

if __name__=='__main__':run()
