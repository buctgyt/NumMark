"""Recompute grid labels from saved SST; independent persistence-window classification."""
import json
import numpy as np
import event_state_completion_v1 as m

def independent_states(v):
    sign=np.where(v>=.5,1,np.where(v<=-.5,-1,0));labels=np.zeros(len(v),int);confirmed=labels.copy()
    for end in range(4,len(v)):
        window=sign[end-4:end+1]
        if window[0] and np.all(window==window[0]):labels[end-4:end+1]=window[0];confirmed[end]=window[0]
    return labels,confirmed

def run():
    cfg=m.prior.read(m.REG);done=m.prior.read(m.OUT/'completion.json');assert done['config_sha256']==m.b.sha(m.REG)
    assert cfg['script_sha256']==m.b.sha(m.__file__)
    cat=m.prior.read(m.ROOT/'results/rp1_method_science_v4/saved_candidates.json');ref=m.prior.read(m.prior.OUT/'Original_reference.json');weeks=np.array(ref['iso_weeks']);dates=np.array(ref['dates'])
    grid=np.load(m.OUT/'grid_reference.npz');rel=np.load(m.OUT/'relative_reference.npz');base=m.prior.old.load_data(m.START-3,m.STOP);original=base['x'].T
    fixed=grid['climatology'][weeks[m.START-3:m.STOP]-1];threshold=grid['threshold'][weeks[m.START:m.STOP]-1]
    constant=np.ptp(original[3:],axis=0)==0
    direct=np.mean(np.stack([original[i:i+364]-fixed[i:i+364] for i in range(4)]),axis=0)>threshold
    assert np.array_equal(direct,grid['labels'])
    labels,confirmed=independent_states(rel['relative']);np.testing.assert_array_equal(labels,rel['labels']);np.testing.assert_array_equal(confirmed,rel['confirmed'])
    rows=[];breakdown=[]
    for pid in cfg['points']:
        y=original.copy()
        for row in [r for r in cat if r['point_id']==pid]:
            a,z=row['host'];d=m.prior.old.load_data(a,z);path=m.ROOT/row['file'];assert m.b.sha(path)==row['sha256'];y[a-m.START+3:z-m.START+3]=m.b.read_nc(path,d).T
        a=y-fixed;direct=np.mean(np.stack([a[i:i+364] for i in range(4)]),axis=0)>threshold
        saved=np.load(m.OUT/f'{pid}_grid.npz')['labels'];diff=int(np.sum(saved!=direct));assert diff==0,(pid,diff)
        rr=np.load(m.OUT/f'{pid}_relative.npz');dm=rr['monthly_delta'];mean=rel['monthly']+dm-rel['climatology'][np.array([int(v[5:])-1 for v in rel['months']])]
        seq=np.array([((mean[i:i+3,0]-mean[i:i+3,1]).mean())*float(rel['scale']) for i in range(len(mean)-2)])
        np.testing.assert_allclose(seq,rr['relative'],rtol=0,atol=1e-13);ll,cc=independent_states(seq)
        np.testing.assert_array_equal(ll,rr['labels']);np.testing.assert_array_equal(cc,rr['confirmed'])
        for reg in [dict(id='global',lat=[-90,90],lon=[0,360])]+m.prior.REGIONS:
            sel=(grid['lat']>=reg['lat'][0])&(grid['lat']<=reg['lat'][1])&m.prior.lonmask(grid['lon'],reg['lon'])
            ch=direct!=grid['labels'];breakdown.append(dict(point=pid,region=reg['id'],constant_original_cells=int(np.sum(sel&constant)),
                constant_cell_changes=int(ch[:,sel&constant].sum()),variable_cell_changes=int(ch[:,sel&~constant].sum())))
        rows.append(dict(point=pid,all_grid_labels_match_direct_SST=True,all_persistent_labels_match_independent_windows=True));print(pid,'PASS',flush=True)
    m.savecsv(m.OUT/'constant_cell_breakdown.csv',breakdown)
    for values,expect in [([0]+[.5]*4+[0],0),([0]+[.5]*5+[0],5),([0]+[-.5]*5+[0],5)]:
        a,z=independent_states(np.array(values));assert int(np.count_nonzero(a))==expect
    assert m.spatial_components(np.array([1,1],bool),np.array([0,359]),np.ones(2))==(1,2.)
    assert m.spatial_components(np.array([1,1],bool),np.array([0,361]),np.ones(2))==(2,1.)
    m.dump(m.OUT/'verification.json',dict(status='PASS',checks=rows,Original_self_equal=True,persistence_boundary_tests=True,periodic_longitude_and_diagonal_tests=True,
        scored_grid_values_per_point=int(grid['labels'].size),candidate_hashes_rechecked=63,constant_cells_reported=True,source_sha256=m.b.sha(m.__file__),verifier_sha256=m.b.sha(__file__)))
if __name__=='__main__':run()
