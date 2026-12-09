import json,csv,hashlib,struct
from pathlib import Path
import numpy as np
from scipy.special import expit,ndtr

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/shehab_v0.8.3';OLD=ROOT/'results/shehab_v0.8.2';BASE=ROOT/'results/shehab_v0.8.1'
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def writecsv(p,rows):
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def stat(x):
    x=np.asarray(x);return dict(mean=float(x.mean()),median=float(np.median(x)),p05=float(np.quantile(x,.05)),p95=float(np.quantile(x,.95)),min=float(x.min()),max=float(x.max()))
def grouping(pk):
    key=hashlib.sha256(b'OWB-Shehab-v081-development').digest()
    return np.array([int.from_bytes(hashlib.sha256(key+hashlib.sha256(struct.pack('>III',*map(int,r))+key).digest()).digest(),'big')%128 for r in pk])

def main():
    profiles=read(OLD/'abc_summary.json')+read(OLD/'grid_summary.json')
    bits=[];mappings=[];geometry=[];boundary=[];fitchecks=[];comparisons=[];allhosts={}
    for result in profiles+[read(BASE/'synthetic_A/summary.json')]:
        name=result['name'];folder=BASE/name if name=='synthetic_A' else OLD/name
        a=np.load(folder/'original.npz');b=np.load(folder/'watermarked.npz');pk=a['pk'];x=a['values'];y=b['values']
        assert np.array_equal(pk,b['pk']);g=grouping(pk);gd=grouping(b['pk'])
        side=read(folder/'detector_sidecar.json');logs=read(folder/'embedding_log.json');recovery=read(folder/'Positive_recovery.json');claim=read(folder/'registered_claim.json')['bits']
        rec={v['partition']:v for v in recovery['partition_statistics']};log={v['partition']:v for v in logs['partitions']}
        votes=np.zeros((16,2),int);local=[];xclasses=[[],[]];eqref=0;eqt=0
        for k in range(128):
            ids=np.flatnonzero(g==k);ids=np.array(sorted(ids,key=lambda j:tuple(pk[j])))
            xd=x[ids];yd=y[ids];bit=claim[k%16];n=len(ids);T=side['T_star']
            pre_ref=xd.mean()+.75*xd.std();post_ref=yd.mean()+.75*yd.std()
            pre=float(np.count_nonzero(xd>=pre_ref)/n);post=float(np.count_nonzero(yd>=post_ref)/n)
            eqref+=int(np.sum(xd==pre_ref)+np.sum(yd==post_ref));eqt+=int(post==T)
            assert pre==float(np.mean(xd>pre_ref)) and post==rec[k]['tail']==log[k]['hard_tail']
            decoded=int(post>=T);assert decoded==rec[k]['bit'];votes[k%16,decoded]+=1
            assert bit==log[k]['bit'] and n==log[k]['n']
            sign=2*bit-1;required=max(0.,-sign*(pre-T));move=sign*(post-pre)
            initially_wrong=(pre<T) if bit else (pre>=T)
            delta=yd-xd;bound=np.full(n,2.) if name=='synthetic_A' else .005*abs(xd)
            lower=-bound if name=='synthetic_A' else np.maximum(-bound,-5-xd)
            upper=bound if name=='synthetic_A' else np.minimum(bound,40-xd)
            violation=float(max(0,np.max(lower-delta),np.max(delta-upper)))
            alpha=result['profile']['alpha_f']
            obj0=float(np.mean(expit(alpha*(xd-pre_ref))));obj1=float(np.mean(expit(alpha*(yd-post_ref))))
            assert abs(sign*obj0-log[k]['objective_initial_signed'])<1e-13
            assert abs(sign*obj1-log[k]['objective_final_signed'])<1e-13
            assert violation<1e-12 and sign*(obj1-obj0)>=-1e-12
            xclasses[bit].append(post)
            row={'profile':name,'partition_id':k,'target_bit':bit,'tuple_count':n,'numeric_min':float(xd.min()),'numeric_max':float(xd.max()),'mean':float(xd.mean()),'std':float(xd.std()),
                 'pre_statistic':pre,'T_star':T,'pre_margin':pre-T,'crossing_direction':'up_to_at_least_T' if bit else 'down_below_T',
                 'post_statistic':post,'post_margin':post-T,'statistic_change':post-pre,'target_directed_change':move,
                 'initially_wrong_side':initially_wrong,'required_distance':required,'move_required_ratio':move/required if required>0 else None,
                 'post_bit_correct':decoded==bit,'RMSE':float(np.sqrt(np.mean(delta**2))),'max_delta':float(np.max(abs(delta))),
                 'objective_before':obj0,'objective_after':obj1,'signed_objective_improvement':sign*(obj1-obj0),'constraint_residual_max':violation,
                 'mean_bound_over_partition_std':float(bound.mean()/xd.std())}
            local.append(row)
        expected=[int(v[1]>v[0]) if v[0]!=v[1] else None for v in votes];assert expected==recovery['bits']
        if name!='synthetic_A':
            geometry+=local
            for j in range(16):
                bits.append({'profile':name,'bit_index':j,'target_bit':claim[j],'decoded_bit':'ERASURE' if expected[j] is None else expected[j],'erasure':expected[j] is None,'correct':expected[j]==claim[j]})
                e=[k for k in range(128) if k%16==j and log[k]['n']>=10]
                d=[k for k in rec if k%16==j]
                membership=all(np.array_equal(np.flatnonzero(g==k),np.flatnonzero(gd==k)) for k in e)
                mappings.append({'profile':name,'bit_index':j,'target_bit':claim[j],'embedding_partitions':json.dumps(e),'detection_partitions':json.dumps(sorted(d)),
                                 'same_partition_sets':e==sorted(d),'same_tuple_membership':membership,'PK_equal':True,'key_equal':True,'hash_formula':'SHA256(K||SHA256(PK||K)) mod128','ordering':'ascending uint32 PK tuple','payload_index_rule':'partition_id mod16'})
        f=logs['threshold_fit'];t=side['T_star'];p0=len(xclasses[0])/128
        mu0,mu1=map(np.mean,xclasses);sd0,sd1=[max(float(np.std(v)),1e-12) for v in xclasses]
        risk=lambda z:(1-p0)*ndtr((z-mu1)/sd1)+p0*ndtr((mu0-z)/sd0)
        fine=np.linspace(0,1,10001);risk_actual=float(risk(t));assert risk_actual<=float(np.min(risk(fine)))+1e-12
        assert abs(mu0-f['mu0'])<1e-14 and abs(mu1-f['mu1'])<1e-14
        fitchecks.append({'profile':name,'T_star':t,'risk':risk_actual,'grid_min_risk':float(np.min(risk(fine))),'same_fit_classes':True,
                          'mu0':float(mu0),'mu1':float(mu1),'sigma0':sd0,'sigma1':sd1,'separation_over_pooled_sigma':float((mu1-mu0)/np.sqrt((sd0**2+sd1**2)/2))})
        boundary.append({'profile':name,'values_equal_ref_pre_or_post':eqref,'partition_statistics_equal_T':eqt})
        allhosts[name]=local
    writecsv(OUT/'bit_failure_matrix.csv',bits);writecsv(OUT/'partition_mapping_audit.csv',mappings);writecsv(OUT/'threshold_geometry.csv',geometry)
    writecsv(OUT/'boundary_audit.csv',boundary);writecsv(OUT/'threshold_fit_audit.csv',fitchecks)
    rates=[];wide=[]
    for j in range(16):
        entries=[r for r in bits if r['bit_index']==j];rates.append({'bit_index':j,'target_bit':entries[0]['target_bit'],'failed_profiles':sum(not r['correct'] for r in entries),'total_profiles':12,'failure_rate':sum(not r['correct'] for r in entries)/12})
        wide.append({'bit_index':j,'target_bit':entries[0]['target_bit'],**{r['profile']:r['decoded_bit'] for r in entries},'failure_rate':rates[-1]['failure_rate']})
    writecsv(OUT/'per_bit_failure_rate.csv',rates);writecsv(OUT/'bit_failure_matrix_wide.csv',wide)
    # Deterministic examples: first 3 partition IDs of each bit in each requested category.
    for bit in [0,1]:
        syn=[r for r in allhosts['synthetic_A'] if r['target_bit']==bit and r['post_bit_correct']][:3]
        sea=[r for r in allhosts['abc_A'] if r['target_bit']==bit and not r['post_bit_correct']][:3]
        for pair,(a,b) in enumerate(zip(syn,sea)):
            comparisons.extend([{'pair':f'{bit}-{pair}','host':'synthetic',**a},{'pair':f'{bit}-{pair}','host':'OISST',**b}])
    writecsv(OUT/'synthetic_oisst_comparison.csv',comparisons)
    summaries=[]
    for name,rows in allhosts.items():
        for bit in [0,1]:
            r=[v for v in rows if v['target_bit']==bit]
            for field in ['pre_margin','post_margin','target_directed_change','required_distance']:
                summaries.append({'profile':name,'target_bit':bit,'metric':field,**stat([v[field] for v in r])})
    writecsv(OUT/'threshold_geometry_summary.csv',summaries)
    a=allhosts['abc_A'];wrong=[r for r in a if not r['post_bit_correct']];need=[r for r in a if r['initially_wrong_side'] and r['required_distance']>0]
    dump(OUT/'summary.json',{'always_failed_bits':[r['bit_index'] for r in rates if r['failure_rate']==1],
         'same_failure_set_all_profiles':len({tuple(r['bit_index'] for r in bits if r['profile']==p['name'] and not r['correct']) for p in profiles})==1,
         'all_mapping_checks_pass':all(r['same_partition_sets'] and r['same_tuple_membership'] for r in mappings),
         'boundary_hit_count':sum(r['values_equal_ref_pre_or_post']+r['partition_statistics_equal_T'] for r in boundary),
         'A_failed_partition_margin_absolute':stat([abs(r['post_margin']) for r in wrong]),
         'A_initially_wrong_count':len(need),'A_initially_wrong_required_distance':stat([r['required_distance'] for r in need]),
         'A_initially_wrong_movement':stat([r['target_directed_change'] for r in need]),
         'A_initially_wrong_ratio':stat([r['move_required_ratio'] for r in need]),
         'A_initially_wrong_crossed':sum(r['post_bit_correct'] for r in need),
         'A_unchanged_hard_stat':sum(r['statistic_change']==0 for r in a),
         'all_threshold_fit_checks_pass':True,'no_optimizer_search':True})
    dump(OUT/'host_stages.json',{name:{'mean_bound_over_std':float(np.mean([r['mean_bound_over_partition_std'] for r in allhosts[name]])),
         'pre_tail':stat([r['pre_statistic'] for r in allhosts[name]]),'post_tail':stat([r['post_statistic'] for r in allhosts[name]]),
         'abs_statistic_movement':stat([abs(r['statistic_change']) for r in allhosts[name]])} for name in ['synthetic_A','abc_A']})
    print(json.dumps(read(OUT/'summary.json'),indent=2))

if __name__=='__main__':main()
