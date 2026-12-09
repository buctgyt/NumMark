"""Check stored score support, budgets and constraints without rerunning tasks."""
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import literature_comparison_v9 as r

def main():
    r.check_frozen();rows=[];pending=[]
    for method,datasets in r.PANEL.items():
        for did in datasets:
            for repeat in range(3):
                folder=r.OUT/'execution'/did/method/'validation'/f'r{repeat}'
                if not (folder/'record.json').exists():pending.append([method,did,repeat]);continue
                rec=r.read(folder/'record.json')
                a,m,rep,idx,neg,raw,ticks,represented,x,*_=r.context(did,'validation')
                with np.load(folder/'candidate.npz',allow_pickle=False) as f:saved=f['values']
                with np.load(folder/'prediction.npz',allow_pickle=False) as f:pred=f['prediction']
                with np.load(r.OUT/'controls'/did/'validation/arrays.npz',allow_pickle=False) as f:baseline=f['represented_prediction']
                assert not np.intersect1d(idx,neg).size
                assert np.all(a['split'][idx]==3) and np.all(a['split'][neg]==3)
                if did in ('D09','D10'):
                    phase=a['split'][a['task_target_indices']]==3
                    affected=np.isin(a['task_input_indices'][phase],idx).any(axis=1)
                else:
                    scoring=np.flatnonzero((a['split']==3)&a.get('eligible',np.ones(len(a['split']),bool)))
                    affected=np.isin(scoring[:,None]-np.arange(6)[None,:],idx).any(axis=1) if did=='D16' else np.isin(scoring,idx)
                assert int(affected.sum())==rec['affected_scored_samples']
                assert np.array_equal(pred[~affected],baseline[~affected]),(did,method,repeat,'outside support changed')
                delta=rep.encode(saved).reshape(x.shape)-x
                bound=np.minimum(10,np.floor(.01*rep.std/rep.quantum+1e-10))
                budget=bool(np.all(abs(delta)<=bound+1e-9));assert budget==rec['budget_pass']
                ints,lower,upper=r.old.training(did)[2:];flat=saved.reshape(-1,saved.shape[-1])
                fields=bool(np.isfinite(flat).all() and (flat>=lower).all() and (flat<=upper).all() and (not ints or np.array_equal(flat[:,ints],np.rint(flat[:,ints]))))
                assert fields==rec['field_constraints_pass']
                rows.append(dict(dataset=did,method=method,repeat=repeat,affected_predictions=int(affected.sum()),
                    total_predictions=len(pred),outside_support_unchanged=True,budget_pass=budget,field_constraints_pass=fields))
    r.write(r.OUT/'support_audit.json',dict(status='pending' if pending else 'verified',pending=pending,records=rows))
    print('SUPPORT_AUDIT',len(rows),'PENDING',pending)

if __name__=='__main__':main()
