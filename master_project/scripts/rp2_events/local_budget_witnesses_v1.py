"""Two post-confirmation single-edit science checks, not watermark candidates."""
import numpy as np
import block_confirmation_v1 as k


def run():
    b,r,n,a,out=k.b,k.r,k.n,k.a,k.OUT
    if (out/'single_edit_witnesses.json').exists():raise RuntimeError('Witnesses exist')
    k.initialize(True);mm=k.f.masks(2024);annual=n.YEARS==2024;days=np.flatnonzero(annual)
    select=(n.DATES[annual]>=np.datetime64('2024-10-01'))&(n.DATES[annual]<=np.datetime64('2024-10-31'))
    examples=[]
    for direction,delta in enumerate([-1,1]):
        possible=mm['single'][direction]&~mm['local'][direction]&select[:,None]&(n.C['region_id']==3)[None,:]
        t,j=map(int,np.argwhere(possible)[0]);global_t=int(days[t]);z=n.PACK.copy();z[global_t,j]+=delta
        metrics,_=r.scientific(z,a.REFERENCE,a.CL,a.DC,n.DATES,a.TROP,n.Q)
        assert metrics['all_target_states_preserved'] and all(value==0 for name,value in metrics.items() if name.startswith('event_'))
        examples.append(dict(date=str(n.DATES[global_t]),latitude=float(n.C['lat'][j]),longitude=float(n.C['lon'][j]),
            original_ticks=int(n.PACK[global_t,j]),delta_ticks=delta,scale_C=n.Q,err_ticks=int(n.ERR[global_t,j]),
            local_budget_C=float(a.CONSTRAINTS.local_budget[global_t,j]),**metrics,
            full_payload_embedded=False,original_and_six_candidates_unchanged=True))
    b.dump(out/'single_edit_witnesses.json',dict(status='PASS',examples=examples,
        interpretation='These isolated modifications preserve recomputed events. Combining them with other edits is not automatically safe; no 64-bit feasible joint embedding is claimed.',
        script_sha256=b.sha(r.Path(__file__))))


if __name__=='__main__':run()
