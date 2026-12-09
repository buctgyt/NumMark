"""Detection-only revision with a recorded V1 failure and fresh held-out keys."""
import time
from concurrent.futures import ProcessPoolExecutor
import block_controls_v1 as v

b,r=v.b,v.r
REG=r.ROOT/'configs/rp2_events/block_detection_v2.json'
OUT=r.ROOT/'results/rp2_events_block_detection_v2'


def init():
    v.init_nulls()
    v.CFG['null_domain']=b.read(REG)['null_domain']


def collect(stage,count):
    records=[]
    with ProcessPoolExecutor(max_workers=4,initializer=init) as pool:
        for i,row in enumerate(pool.map(v.null_family,[(stage,i) for i in range(count)])):
            records.append(row)
            if (i+1)%10==0:print(stage,i+1,'/',count,flush=True)
    b.dump(OUT/f'{stage}_families.json',records);return records


def run():
    if (OUT/'start.json').exists():raise RuntimeError('Preserve started detection revision')
    OUT.mkdir(exist_ok=True);cfg=b.read(REG);candidate=b.read(v.REG)
    files=[REG,r.Path(__file__),v.REG,r.Path(v.__file__),r.Path(v.c.__file__),
           v.OUT/'hosts.csv',v.OUT/'positive_raw.csv',v.OUT/'generation.json',v.OUT/'verification.json',
           v.OUT/'detection.json',v.OUT/'thresholds.json']
    b.dump(OUT/'start.json',dict(config=cfg,hashes={str(p.relative_to(r.ROOT)):b.sha(p) for p in files},
        started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        v1_validation_now_development=True,new_independent_scientific_data=False))
    cal=collect('calibration',cfg['calibration_families']);positive=b.rows(v.OUT/'positive_raw.csv');floors={}
    for method in candidate['methods']:
        name=method['id'];records=[dict(agreement=z['maxima'][name],crc=z['maxima'][name]>=0,eligible=True) for z in cal]
        records += [dict(agreement=float(z['agreement']),crc=z['crc']=='True',eligible=z['eligible']=='True')
                    for z in positive if z['method']==name and z['host']=='Original']
        floors[name]=max(cfg['minimum_agreement'],v.c.calibration_floor(records))
    b.dump(OUT/'thresholds.json',dict(thresholds=floors,rule=cfg['threshold_rule'],calibration_sha256=b.sha(OUT/'calibration_families.json')))
    validation=collect('validation',cfg['validation_families']);total=cfg['validation_families']
    for z in positive:
        z['detector_accept']=z['crc']=='True' and z['eligible']=='True' and float(z['agreement'])>=floors[z['method']]
        z['recovered_and_accepted']=z['detector_accept'] and z['payload_recovered']=='True'
    b.savecsv(OUT/'positive_detection.csv',positive)
    summary=[];hosts=b.rows(v.OUT/'hosts.csv')
    for method in candidate['methods']:
        name=method['id'];pp=[z for z in positive if z['method']==name and z['host']=='marked']
        month=[z for z in pp if z['region']!='-1' and z['time_scale']=='month']
        hh=[z for z in hosts if z['method']==name];nf=sum(z['maxima'][name]>=floors[name] for z in validation)
        science=lambda z:z['all_target_states_preserved']=='True' and all(int(z[k])==0 for k in z if k.startswith('event_'))
        summary.append(dict(method=name,monthly_queries=len(month),monthly_payload_correct=sum(z['payload_recovered']=='True' for z in month),
            monthly_recovered_and_accepted=sum(z['recovered_and_accepted'] for z in month),
            all_queries=len(pp),all_queries_recovered_and_accepted=sum(z['recovered_and_accepted'] for z in pp),
            science_preserved_hosts=sum(science(z) for z in hh),physical_pass_hosts=sum(z['input_conditions_pass']=='True' for z in hh),
            changed_min=min(int(z['changed']) for z in hh),changed_max=max(int(z['changed']) for z in hh),
            RMS_min_C=min(float(z['RMS_C']) for z in hh),RMS_max_C=max(float(z['RMS_C']) for z in hh),
            decoder_aux_min_bytes=min(int(z['decoder_aux_bytes']) for z in hh),decoder_aux_max_bytes=max(int(z['decoder_aux_bytes']) for z in hh),
            correct_key_original_accepts=sum(z['detector_accept'] for z in positive if z['method']==name and z['host']=='Original'),
            false_families=nf,families=total,upper95=b.cp_upper(nf,total),threshold=floors[name]))
    joint=sum(any(z['maxima'][m]>=floors[m] for m in floors) for z in validation)
    false=[z for family in validation for z in family['CRC_eligible'] if z['agreement']>=floors[z['method']]]
    for z in summary:
        z['all_registered_requirements']=bool(z['monthly_recovered_and_accepted']==288 and z['all_queries_recovered_and_accepted']==510
            and z['science_preserved_hosts']==6 and z['physical_pass_hosts']==6 and z['upper95']<=.01
            and z['correct_key_original_accepts']==0 and b.cp_upper(joint,total)<=.01)
    b.savecsv(OUT/'summary.csv',summary);b.dump(OUT/'false_accepts.json',false)
    b.dump(OUT/'detection.json',dict(status='COMPLETE',families=total,joint_false_families=joint,joint_upper95=b.cp_upper(joint,total),
        validation_queries=sum(sum(z['query_counts'].values()) for z in validation),summary=summary))
    for path,digest in b.read(OUT/'start.json')['hashes'].items():assert b.sha(r.ROOT/path)==digest,path
    for z in hosts:
        path=r.ROOT/z['host_path'];assert b.sha(path)==z['host_sha256']
        if z['decoder_aux_sha256']:assert b.sha(path.parent/'decoder_aux.json')==z['decoder_aux_sha256']
    b.dump(OUT/'completion.json',dict(status='COMPLETE_REVISED_DETECTION',candidate_hosts_unchanged=True,
        candidate_verification_sha256=b.sha(v.OUT/'verification.json'),
        simple_controls_passing=[z['method'] for z in summary if z['all_registered_requirements']],
        new_scientific_independent_confirmation=False,complex_joint_algorithm_started=False,
        hashes={p.name:b.sha(p) for p in OUT.iterdir() if p.is_file() and p.suffix in ['.json','.csv']}))
    print('Revised detection complete; joint false families',joint,'/',total,flush=True)


if __name__=='__main__':run()
