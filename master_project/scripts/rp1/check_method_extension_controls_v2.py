"""Post-run native/projection controls; no parameter or threshold changes."""
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark import method_extension2 as panel
from watermark.benchmark.coverage4_methods import Method,derived_key
from watermark.benchmark.common import dump,legacy
from watermark.benchmark.datasets import Dataset
from watermark import literature_v11 as wave

OUT=ROOT/'results/rp1_method_extension_v2';CFG=ROOT/'configs/rp1/method_extension_v2/protocol.json'


def bit_quality(decoded,claim):
    decoded=np.asarray(decoded)
    return dict(errors_including_erasures=int(np.count_nonzero(decoded!=claim)),
        erased_bits=int(np.count_nonzero(decoded<0)),bits=decoded.tolist())


def native_decode(m,q,key,side):
    if m.name=='Ontology-guided':return m.detect(q*m.q,key,side)['bits']
    votes=np.zeros((64,2),int)
    for label,indices in m.blocks:
        k=derived_key(key,m.context+'/'+label);v=q.ravel()[indices]
        if m.name=='Dataset-DWT':votes+=np.asarray(wave.dwt_decode(v,k,m.p)['votes'])
        else:
            mapping=wave.rng(k,'RCV/message-map').integers(0,64,len(v))
            decoded=np.array([legacy('expanded_methods_v4').group_bit(target,k) for _,target in v])
            np.add.at(votes,(mapping,decoded),1)
    return wave.votes_to_bits(votes)


def main():
    cfg=panel.locked(CFG,OUT);controls=[]
    # Explicit known signal with no within-group input-mean imbalance.
    x=np.full((12000,1),500.)
    data=Dataset(dict(id='Ontology-implementation-control',domain='general'),x,
        dict(row_ids=np.arange(len(x)).astype(str),column_ids=np.array(['value'])),Path('synthetic'),'',{})
    p=dict(quantum=1.,budget_ticks=1,bounds_ticks=[[0,1000]])
    m=Method('Ontology-guided',p,data,8);key=b's'*32;payload=b'a'*8
    proposal,side,diag=m.embed(x,key,payload);expected=np.unpackbits(np.frombuffer(payload,np.uint8))
    decoded=m.detect(proposal,key,side)
    assert decoded['bits']==expected.tolist() and abs(proposal-x).max()<=1
    assert not m.audit_saved(x,proposal)['relation_violations']
    for e in cfg['datasets']:
        for point in e['methods']:
            if point['name']=='Medical-CP':continue
            folder=OUT/'validation'/e['id']/(point['name']+'_r0');r=panel.read(folder/'record.json')
            if r['status']!='evaluated':continue
            data,mask,sel,m,label,key,payload,root=panel.context(e,point,'validation',0)
            proposal,side,diag=m.embed(sel.values,key,payload);saved=data.read_candidate(folder/('candidate'+data.suffix))[mask]
            claim=np.unpackbits(np.frombuffer(payload,np.uint8))
            before=native_decode(m,proposal/m.q,key,side);after=m.detect(saved,key,side)['bits']
            assert after==r['positive']['bits']
            entry=dict(dataset=e['id'],method=m.name,repeat=0,
                native_proposal=bit_quality(before,claim),saved_artifact=bit_quality(after,claim),
                changed_by_common_projection=r['projection']['changed_by_projection'],
                proposal_budget_pass=r['projection']['proposal_budget_pass'])
            if m.name=='Ontology-guided':
                gs=[g for b in diag['blocks'] for g in b['groups'] if 'target_cell_met' in g]
                entry.update(nonempty_groups=len(gs),native_target_cell_met=sum(g['target_cell_met'] for g in gs),
                    relation_violations=diag['relation_violations'])
            controls.append(entry)
    dump(OUT/'implementation_controls.json',dict(passed=True,
        no_parameters_fit_or_thresholds_changed=True,
        scope='post-run implementation controls; first registered validation repeat per compatible sequence/relation combination, not best-repeat selection',
        ontology_known_signal_64_bits_decoded=True,synthetic_control_not_a_benchmark_dataset=True,
        supported_real_combinations_checked=len(controls),native_and_saved_checks=controls))
    print('Known-signal and native-versus-saved controls passed',flush=True)


if __name__=='__main__':main()
