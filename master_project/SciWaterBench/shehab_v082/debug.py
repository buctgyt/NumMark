import json,csv,hashlib,sys,time
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.special import expit
from shehab_v081 import runner as old
from shehab_v081.method import partitions,tail,smooth,detect,verify

PROJECT=Path(__file__).resolve().parents[1];OUT=PROJECT/'results/shehab_v0.8.2';HISTORY=PROJECT/'results/shehab_v0.8.1'
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def csvout(p,rows):
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def stats(x):
    x=np.asarray(x)
    return {'min':float(x.min()),'max':float(x.max()),'mean':float(x.mean()),'std':float(x.std()),
            'quantiles':dict(zip(['p01','p05','p25','p50','p75','p95','p99'],map(float,np.quantile(x,[.01,.05,.25,.5,.75,.95,.99]))))}
def bounds(x):
    b=.005*abs(x);return np.maximum(-b,-5-x),np.minimum(b,40-x)

def diagnostic(folder,name,profile,memory=None,synthetic=False):
    a=np.load(folder/'original.npz');b=np.load(folder/'watermarked.npz');pk=a['pk'];x=a['values'];y=b['values']
    side=read(folder/'detector_sidecar.json');logs=read(folder/'embedding_log.json');claim=np.array(read(folder/'registered_claim.json')['bits'])
    g=partitions(pk,old.key(),side['m']); disk=detect(b['pk'],y,old.key(),side)
    mem=detect(pk,memory if memory is not None else y,old.key(),side)
    observed={r['partition']:r for r in disk['partition_statistics']};logged={r['partition']:r for r in logs['partitions']}
    lo,hi=(np.full_like(x,-2),np.full_like(x,2)) if synthetic else bounds(x)
    rows=[];inputs=[];outputs=[];steps=[];prestats=[];poststats=[];error_counts=dict.fromkeys('ABCDEF',0)
    for k in range(side['m']):
        ids=np.flatnonzero(g==k);ids=ids[np.lexsort((pk[ids,2],pk[ids,1],pk[ids,0]))]
        l=logged[k];target=int(claim[k%len(claim)]);before=tail(x[ids],side['c']);after=tail(y[ids],side['c'])
        before_disk=l.get('hard_tail');actual=observed[k]['bit'];expected=int(after>side['T_star']);delta=y[ids]-x[ids]
        mapping=(len(ids)==l['n'] and l['bit']==target and np.array_equal(pk,b['pk']))
        reached=expected==target;correct=actual==target
        reason='NONE'
        if not correct:
            if not mapping:reason='E'
            elif int(before_disk>side['T_star'])==target and not reached:reason='C'
            elif reached:reason='D'
            elif not l['converged']:reason='A'
            elif l['converged']:reason='B'
            else:reason='F'
            error_counts[reason]+=1
        # Conservative attainable hard-tail interval under the unchanged box,
        # using |std(x+d)-std(x)| <= RMS(d). Not a new optimizer or fitted threshold.
        radius=np.maximum(abs(lo[ids]),abs(hi[ids]));eps=float(np.sqrt(np.mean(radius**2)))
        ref_lo=float(np.mean(x[ids]+lo[ids])+side['c']*max(0,x[ids].std()-eps))
        ref_hi=float(np.mean(x[ids]+hi[ids])+side['c']*(x[ids].std()+eps))
        lower_tail=float(np.mean(x[ids]+lo[ids]>ref_hi));upper_tail=float(np.mean(x[ids]+hi[ids]>ref_lo))
        unreachable=(upper_tail<=side['T_star']) if target else (lower_tail>side['T_star'])
        row={'profile':name,'partition_id':k,'target_bit':target,'tuple_count':len(ids),
             'pre_embedding_statistic':before,'T_star':side['T_star'],'pre_margin':before-side['T_star'],
             'optimizer_started':True,'optimizer_terminated':l['termination'] in ['mesh_tolerance','max_sweeps'],
             'termination_reason':l['termination'],'num_sweeps':l['sweeps'],'final_mesh':l['mesh'],
             'post_embedding_statistic':after,'logged_pre_serialization_statistic':before_disk,
             'post_margin':after-side['T_star'],'expected_decoded_bit':expected,'actual_decoded_bit':actual,
             'bit_correct':correct,'RMSE_partition':float(np.sqrt(np.mean(delta**2))),
             'max_delta_partition':float(np.max(abs(delta))),'mean_delta_partition':float(delta.mean()),
             'optimizer_objective_before_signed':l['objective_initial_signed'],'optimizer_objective_after_signed':l['objective_final_signed'],
             'smooth_objective_before':smooth(x[ids],side['c'],profile['alpha_f']),
             'smooth_objective_after':smooth(y[ids],side['c'],profile['alpha_f']),
             'constraint_satisfied':bool(np.all(delta>=lo[ids]-1e-12) and np.all(delta<=hi[ids]+1e-12)),
             'mapping_consistent':mapping,'failure_class':reason,'tail_conservative_lower':lower_tail,
             'tail_conservative_upper':upper_tail,'target_unreachable_at_this_T_bound':bool(unreachable)}
        rows.append(row);prestats.append(before);poststats.append(after)
        z=profile['alpha_f']*(x[ids]-x[ids].mean()-side['c']*x[ids].std());inputs.extend(z);outputs.extend(expit(z))
        steps.extend(profile['mesh_initial']*radius)
    output=np.array(outputs);input_=np.array(inputs)
    representation={'name':name,'numeric':stats(x),'pre_partition_statistic':stats(prestats),'post_partition_statistic':stats(poststats),
                    'T_star':side['T_star'],'sigmoid_input':stats(input_),'sigmoid_output':stats(output),
                    'saturated_fraction_1e_6':float(np.mean((output<=1e-6)|(output>=1-1e-6))),
                    'abs_sigmoid_input_gt20_fraction':float(np.mean(abs(input_)>20)),
                    'sigmoid_derivative_p1mp':stats(output*(1-output)),
                    'physical_initial_mesh_steps':stats(steps),'error_partition_counts':error_counts,
                    'incorrect_partitions':sum(error_counts.values()),'unreachable_at_fixed_T_conservative_bound':sum(r['target_unreachable_at_this_T_bound'] for r in rows),
                    'hard_stat_unchanged_partitions':sum(r['pre_embedding_statistic']==r['post_embedding_statistic'] for r in rows),
                    'threshold_fit':{k:v for k,v in logs['threshold_fit'].items() if k not in ['Xmin','Xmax']}}
    isolation={'new_embedding_memory_available':memory is not None,'memory_disk_statistics_and_bits_equal':mem==disk,
               'memory_BER':verify(mem,claim),'disk_BER':verify(disk,claim),
               'embedding_logged_statistics_equal_disk':all(r['logged_pre_serialization_statistic']==r['post_embedding_statistic'] for r in rows),
               'candidate_array_roundtrip_exact':bool(np.array_equal(memory,y)) if memory is not None else None}
    csvout(OUT/(name+'_partition_diagnostics.csv'),rows);dump(OUT/(name+'_representation.json'),representation);dump(OUT/(name+'_serialization_isolation.json'),isolation)
    bitrows=[]
    for j in range(len(claim)):
        relevant=[r for r in rows if r['partition_id']%len(claim)==j]
        bitrows.append({'payload_index':j,'target_bit':int(claim[j]),'decoded_bit':disk['bits'][j],
                        'payload_correct':disk['bits'][j]==int(claim[j]),'votes0':disk['votes'][j][0],'votes1':disk['votes'][j][1],
                        **{'error_partition_class_'+c:sum(r['failure_class']==c for r in relevant) for c in 'ABCDEF'}})
    csvout(OUT/(name+'_payload_decomposition.csv'),bitrows)
    return rows,representation,isolation

def forensic():
    reg=read(HISTORY/'preregistration.json');p=reg['benchmark_fixed']['profiles']
    rows,rep,iso=diagnostic(HISTORY/'oisst_smoke_A','historical_A',p['A'])
    csvout(OUT/'partition_diagnostics.csv',rows)
    _,syn,_=diagnostic(HISTORY/'synthetic_A','synthetic_A',p['A'],synthetic=True)
    dump(OUT/'initial_forensic.json',{'OISST':rep,'synthetic':syn,'serialization':iso})
    print(json.dumps({k:rep[k] for k in ['error_partition_counts','incorrect_partitions','hard_stat_unchanged_partitions','saturated_fraction_1e_6','unreachable_at_fixed_T_conservative_bound']}),flush=True)

def run_profiles(stage):
    old.OUT=OUT
    p=read(HISTORY/'preregistration.json')['benchmark_fixed']
    a=np.load(HISTORY/'oisst_smoke_A/original.npz');pk=a['pk'];x=a['values'];lo,hi=bounds(x);claim=np.array(list(p['payload']),int)
    if stage=='abc':profiles=p['profiles']
    else:
        reg=read(OUT/'development_grid.json');assert hashlib.sha256((OUT/'development_grid.json').read_bytes()).hexdigest()==(OUT/'development_grid.sha256').read_text().strip()
        profiles=reg['profiles']
    summary=[]
    for name,profile in profiles.items():
        condition=stage+'_'+name
        r,y=old.run_condition(condition,pk,x,lo,hi,profile,claim)
        rows,rep,iso=diagnostic(OUT/condition,condition,profile,memory=y)
        r['serialization_isolation']=iso;r['error_partition_counts']=rep['error_partition_counts']
        r['PASS']=r['PASS'] and iso['candidate_array_roundtrip_exact'] and iso['memory_disk_statistics_and_bits_equal']
        summary.append(r);dump(OUT/(stage+'_partial.json'),summary)
    dump(OUT/(stage+'_summary.json'),summary)
    print(stage+' COMPLETE',flush=True)

if __name__=='__main__':
    forensic() if sys.argv[1]=='forensic' else run_profiles(sys.argv[1])
