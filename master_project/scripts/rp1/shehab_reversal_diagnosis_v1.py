"""Replay only existing Shehab products/masks; inspect native partition decisions.
No embedding, threshold fitting, training, or parameter search.
Threshold exchange is a labelled diagnostic, never a recommended attack-tuned receiver.
"""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import recovery_robustness_v1 as R
u,m,A=R.u,R.m,R.A
from SciWaterBench.shehab_v083 import method as native
OUT=ROOT/'reports/rp1_shehab_mechanism_v1'

def score(stats,threshold,bits):
    votes=np.zeros((len(bits),2),int)
    for s in stats:votes[s['partition']%len(bits),int(s['tail']>=threshold)]+=1
    got=np.where(votes[:,0]==votes[:,1],-1,(votes[:,1]>votes[:,0]).astype(int))
    return got,dict(BER=float(np.mean(got!=bits)),wrong_fraction=float(np.mean((got>=0)&(got!=bits))),
                    erased_fraction=float(np.mean(got<0)),
                    bit0_error=float(np.mean(got[bits==0]!=0)),bit1_error=float(np.mean(got[bits==1]!=1)))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    row=next(r for r in m.b.rows() if r['dataset']=='D24' and r['method']=='Shehab')
    reg,base,c,obj,policy=u.selected(row)
    historical=pd.read_csv(ROOT/'reports/rp1_recovery_evaluation_v1/robustness_details.csv',low_memory=False)
    historical=historical[historical.method=='Shehab'].set_index(['configuration','repeat','attack','level','attack_seed'])
    assert c['_coordinate']=='physical'
    print('context',c['raw'].shape,list(c['names']),flush=True)
    allparts=[];results=[];thresholds=[];sources=[];start=time.monotonic()
    for rep in range(3):
        records={'selected':reg['configurations'][rep],'upper':base['checks'][rep]}
        sides={k:A.read(ROOT/v['side_file']) for k,v in records.items()}
        assert records['selected']['key_hex']==records['upper']['key_hex']
        assert records['selected']['payload_hex']==records['upper']['payload_hex']
        key=bytes.fromhex(records['selected']['key_hex']);bits=np.unpackbits(np.frombuffer(bytes.fromhex(records['selected']['payload_hex']),np.uint8))
        for label,record in records.items():
            vals=u.load(ROOT/record['saved_product'])['values'];side=sides[label]
            template=obj if label=='selected' else m.build(row,base)[1]
            node=next(n for n in m.nodes(template) if 'pk' in n.__dict__)
            thresholds.append(dict(configuration=label,repeat=rep,T_star=side['T_star'],field=str(c['names'][node.column]),
                                   field_index=node.column,parameter=node.p['budget_training_sd_fraction'],
                                   original_mean=float(c['raw'][:,node.column].mean()),original_std=float(c['raw'][:,node.column].std()),
                                   marked_mean=float(vals[:,node.column].mean()),marked_std=float(vals[:,node.column].std())))
            sources.append(dict(path=record['saved_product'],sha256=A.sha(ROOT/record['saved_product']),side=record['side_file']))
            for attack in ['none','delete','update','zero']:
                for seed in ([0] if attack=='none' else range(30)):
                    if attack=='none':v=vals;ro=R.clone_receiver(template);level=0
                    else:
                        level=50;z=R.mapping(c,attack,level,seed);v=R.transform(c,vals,z);ro=R.receiver(template,c,z,'Shehab')
                    rn=next(n for n in m.nodes(ro) if 'pk' in n.__dict__)
                    x=np.asarray(v)[rn.indices,rn.column]
                    dec=native.detect(rn.pk,x,key,side);got,sc=score(dec['partition_statistics'],side['T_star'],bits)
                    assert np.array_equal(got,np.array([-1 if b is None else b for b in dec['bits']]))
                    expected=historical.loc[(label,rep,attack,level,seed)]
                    assert abs(sc['BER']-expected.ber)<1e-9,(label,rep,attack,seed,sc['BER'],expected.ber)
                    other=sides['upper' if label=='selected' else 'selected']['T_star']
                    _,swap=score(dec['partition_statistics'],other,bits)
                    results.append(dict(configuration=label,repeat=rep,attack=attack,level=level,attack_seed=seed,
                                        **sc,swapped_threshold_BER=swap['BER'],native_threshold=side['T_star'],
                                        swapped_threshold=other,partitions_used=len(dec['partition_statistics'])))
                    groups=native.partitions(rn.pk,key,side['m'])
                    for s in dec['partition_statistics']:
                        k=s['partition'];xx=x[groups==k];mu=float(xx.mean());sd=float(xx.std());cut=mu+side['c']*sd
                        allparts.append(dict(configuration=label,repeat=rep,attack=attack,attack_seed=seed,partition=k,
                            intended_bit=int(bits[k%len(bits)]),n=len(xx),tail=s['tail'],decision=s['bit'],
                            group_mean=mu,group_std=sd,cut=cut,zero_fraction=float(np.mean(xx==0)),
                            signed_margin=(2*int(bits[k%len(bits)])-1)*(s['tail']-side['T_star']),
                            receiver_threshold=side['T_star']))
            print(label,rep,'replayed',len(results),'seconds',round(time.monotonic()-start,1),flush=True)
    d=pd.DataFrame(results);p=pd.DataFrame(allparts)
    d.to_csv(OUT/'replay.csv',index=False);p.to_csv(OUT/'partition_diagnostics.csv',index=False)
    pd.DataFrame(thresholds).to_csv(OUT/'thresholds.csv',index=False)
    summary=d.groupby(['configuration','attack']).agg(BER=('BER','mean'),wrong_fraction=('wrong_fraction','mean'),
        erased_fraction=('erased_fraction','mean'),bit0_error=('bit0_error','mean'),bit1_error=('bit1_error','mean'),
        swap_BER=('swapped_threshold_BER','mean'),used_groups=('partitions_used','mean')).reset_index()
    summary.to_csv(OUT/'attack_summary.csv',index=False)
    p['partition_error']=p.decision!=p.intended_bit
    ps=p.groupby(['configuration','attack','intended_bit']).agg(tail_mean=('tail','mean'),tail_std=('tail','std'),
        decision_one=('decision','mean'),partition_error=('partition_error','mean'),margin=('signed_margin','mean'),
        group_mean=('group_mean','mean'),group_std=('group_std','mean'),cut=('cut','mean'),
        zero_fraction=('zero_fraction','mean')).reset_index()
    ps.to_csv(OUT/'partition_summary.csv',index=False)
    (OUT/'verification.json').write_text(json.dumps(dict(replayed=len(d),original_BER_matches=True,new_embeddings=0,
        new_attack_seeds=0,refit_thresholds=0,threshold_exchange='diagnostic only',sources=sources,
        code_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
          ['SciWaterBench/shehab_v083/method.py','scripts/rp1/recovery_robustness_v1.py',
           'src/watermark/benchmark/recovery_foundations_v1.py']},elapsed_seconds=time.monotonic()-start),indent=2)+'\n')
    print(summary.to_string(index=False));print(ps.to_string(index=False))

if __name__=='__main__':main()
