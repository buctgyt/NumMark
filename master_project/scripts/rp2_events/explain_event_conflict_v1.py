"""Explain both scientific failures of the bounded identity-syndrome example."""
import numpy as np
import exact_constraint_study_v1 as s


def run():
    a,r,n,b,out=s.a,s.r,s.n,s.b,s.OUT
    target=out/'event_conflict_details.json'
    if target.exists():raise RuntimeError('Existing explanation is immutable')
    a.initialize(); specs={v['id']:v for v in b.read(out/'selected_blocks.json')}
    result=[]
    for row in b.read(out/'impossible_target_components.json'):
        spec=specs[row['block']];j=spec['cell'];sel=n.YEARS==spec['year']
        path=r.ROOT/row['host_path'];assert b.sha(path)==row['host_sha256']
        z=n.PACK.copy();z[sel]=n.read_packed(path);x=z.astype(float)*n.Q
        member,cat,events=r.science.mhw_events(n.DATES,x,a.CL['seasonal'],a.CL['threshold'])
        _,dhw,level,level7=r.science.dhw_metrics(x,a.DC['mmm'])
        om,oc,oe,od,ol,ol7=a.REFERENCE
        changed={}
        for label,new,old in [('MHW_membership',member,om),('MHW_category',cat,oc),
                              ('DHW_daily_level',level,ol),('DHW_7day_level',level7,ol7),
                              ('DHW_ge8',dhw>=8,od>=8)]:
            ids=np.flatnonzero(new[:,j]!=old[:,j])
            changed[label]=[dict(date=str(n.DATES[t]),Original=old[t,j].item(),modified=new[t,j].item(),
                                 Original_DHW=float(od[t,j]),modified_DHW=float(dhw[t,j])) for t in ids]
        dates=[spec['start_index']+i for i in row['positions']]
        result.append(dict(block=row['block'],mapping='identity8',syndrome=row['syndrome'],
                           latitude=spec['latitude'],longitude=spec['longitude'],
                           edits=[dict(date=str(n.DATES[t]),ticks=sign,Original_C=float(n.PACK[t,j]*n.Q),
                                       modified_C=float(z[t,j]*n.Q),MHW_threshold_C=float(a.CONSTRAINTS.threshold[t,j]))
                                  for t,sign in zip(dates,row['signs'])],changes=changed,
                           claim='Both allowed signs tested for the sole required position; other seven identity bits force zero modification. Not an annual-message infeasibility proof.'))
    b.dump(target,result)
    print('Explained',len(result),'signed alternatives')


if __name__=='__main__':run()
