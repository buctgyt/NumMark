"""Post-confirmation explanation only: no candidate/threshold adjustment."""
import numpy as np
import block_confirmation_v1 as k


def run():
    b,r,n,a,out=k.b,k.r,k.n,k.a,k.OUT
    if (out/'failure_diagnosis.json').exists():raise RuntimeError('Diagnosis exists')
    k.initialize(True);cfg=b.read(k.REG);answers=[]
    failures=[z for z in b.rows(out/'primary.csv') if z['host']=='marked' and z['time_scale']=='month'
              and z['region']!='-1' and z['recovered_and_accepted']!='True']
    for year in cfg['years']:
        sel=n.YEARS==year;raw=n.PACK[sel].T.ravel();pk,block,specs,_=k.v.layout(year);mm=k.f.masks(year)
        masks={name:np.array([v.T.ravel() for v in mm[name]]) for name in ['physical','point','local','single']}
        for z in [v for v in failures if int(v['year'])==year]:
            case=next(c for c in a.CASES if c['id']==z['case']);key=n.m.yearkey(k.h.root_key(case),year)
            g,_=k.c.coordinate_maps(pk,key);sp=next(v for v in specs if v['id']==z['query']);ids=sp['_indices']
            frame,word=n.w.frame(bytes.fromhex(case['payload_hex']));bits=k.f.p.parities(raw[ids],g[ids],240)
            capacity={}
            for name,mask in masks.items():
                allowed=np.any(mask[:,ids],axis=0)
                coverage=np.bincount(g[ids][allowed],minlength=240)>0
                correctable=(bits==word)|coverage
                blocked_frames=np.flatnonzero(correctable.reshape(80,3).sum(axis=1)<2)
                capacity[name]=dict(any_direction_values=int(allowed.sum()),groups_with_changeable_values=int(coverage.sum()),
                    unreachable_coded_bits=int(np.count_nonzero(~correctable)),
                    unreachable_frame_indices=blocked_frames.tolist(),majority_target_feasible=bool(not len(blocked_frames)),
                    interpretation='Necessary capacity diagnostic only, individually safe edits may violate windows jointly' if name=='single' else
                    'Ignores cumulative windows; not sufficient scientific feasibility' if name in ['physical','point'] else
                    'Exact attainability for this disjoint-group parity map under the frozen independent local masks and +/-1 edits')
            marked=n.read_packed(out/str(year)/case['id']/'host.nc').T.ravel()[ids]
            final=k.f.p.parities(marked,g[ids],240);decoded=(final.reshape(80,3).sum(axis=1)>=2).astype(np.uint8)
            actual_bad=np.flatnonzero(decoded!=frame)
            assert actual_bad.tolist()==capacity['local']['unreachable_frame_indices']
            answers.append(dict(year=year,case=case['id'],query=z['query'],values=len(ids),
                payload_bit_errors=int(np.count_nonzero(decoded[:64]!=frame[:64])),frame_bit_errors=len(actual_bad),
                coded_bit_errors=int(np.count_nonzero(final!=word)),capacity=capacity,
                candidate_unchanged=True,no_general_scientific_infeasibility_claim=True))
    b.dump(out/'failure_diagnosis.json',dict(status='COMPLETE',failed_month_instances=len(answers),cases=answers,
        conclusion='Frozen independent local-mask/group combination cannot recover these targets. Point-only or individually safe capacity does not establish a feasible joint embedding. No modified candidate was generated.',
        script_sha256=b.sha(r.Path(__file__))))
    print('Explained',len(answers),'failed monthly cases',flush=True)


if __name__=='__main__':run()
