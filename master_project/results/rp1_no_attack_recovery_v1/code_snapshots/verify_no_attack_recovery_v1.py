"""Independent saved-product checks and paired historical-credential validation."""
from pathlib import Path
import csv,json,sys
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import no_attack_recovery_v1 as run
from scripts.rp1 import no_attack_recovery_refinement_v1 as refine

def selections():
    out=[]
    for row in csv.DictReader(run.INVENTORY.open(encoding='utf-8-sig')):
        folder=run.OUT/'execution'/row['dataset']/row['method'];r=run.read(folder/'summary.json');stage='initial'
        rp=run.OUT/'refinement'/row['dataset']/row['method']/'summary.json'
        if rp.exists():
            s=run.read(rp)
            if s['status']=='zero_ber_original_budget' or (s['status']=='zero_ber_wider_budget' and not r['status'].startswith('zero_ber')):
                r=s;folder=rp.parent;stage='refinement'
        if r['status'].startswith('zero_ber'):out.append((row,r,folder,stage))
    return out

def rebuild_initial(row,rec):
    c,obj,_=refine.original_construct(row,'validation');cols=rec.get('selected_columns');name=row['method']
    if cols is not None:
        from watermark.benchmark.legacy_adapters_v4 import make_method
        full=c['x'];cols=np.asarray(cols,int);x=full[:,cols];names=np.asarray(c['names'])[cols]
        seq=c.get('seq',c['raw'].shape[-2] if c['raw'].ndim>=3 else None)
        b=2 if name=='QIM' else max(1,int(run.budget(c)[cols].min()))
        obj=make_method(name,x,c['ids'],names,row['dataset']+'/clean-v1/validation',c['fit'][:,cols],c.get('m',{}),
                        budget_ticks=b,sequence_length=seq,sample_index=c.get('times'))
        c=dict(c,x=x)
    inner=obj.method if hasattr(obj,'method') and not isinstance(obj.method,str) else obj
    inner.p.update(rec['parameters'])
    if name=='Sion':inner.sion['search_iterations']=rec['parameters'].get('search_iterations',16)
    return c,obj,cols

def verify_one(item):
    row,selected,folder,stage=item;dest=run.OUT/'paired_confirmation'/row['dataset']/row['method']
    if (dest/'verification.json').exists():return run.read(dest/'verification.json')
    checks=[]
    for i,record in enumerate(selected['validation']):
        directory=folder/'validation'/f'r{i}';disk=run.read(directory/'record.json')
        for fn,h in disk['artifacts'].items():assert run.sha(directory/fn)==h
        assert disk['payload_hex']==record['payload_hex']
        values=np.load(directory/'candidate.npz',allow_pickle=False)['values'];side=run.read(directory/'side.json')
        if stage=='refinement':
            refine.ACTIVE=selected.get('selected_spec');c,obj,_=refine.construct(row,'validation');cols=None
        else:c,obj,cols=rebuild_initial(row,disk)
        y=(values if c.get('dem') else c['rep'].encode(values)).reshape(-1,len(c['names']))
        if cols is not None:y=y[:,cols]
        decoded=run.decode(obj,c,y,side,bytes.fromhex(disk['key_hex']),bytes.fromhex(disk['payload_hex']))
        assert decoded['ber']==0 and decoded['crc'] is not False,(row,decoded)
        assert decoded['decoded_bits']==disk['stages']['saved_unclipped']['decoded_bits']
        checks.append(dict(repeat=i,ber=decoded['ber'],artifact_hashes_match=True,independent_saved_decode_matches=True))
    # Paired comparison with all original keys/messages, while fixing the
    # already selected configuration. No fallback tuning after these outcomes.
    if stage=='refinement':
        refine.ACTIVE=selected.get('selected_spec');run.construct=refine.construct;profile='native_default'
    else:run.construct=refine.original_construct;profile=selected['selected_profile']
    paired=[]
    for i in range(3):
        r=run.run_once(row,'validation',i,profile,dest/f'r{i}',historical=True)
        r['paired_original_credentials']=True
        r['purpose']='same original input/key/message, new fixed parameters; not an identical historical replay'
        r.pop('replay_valid',None);r.pop('saved_projected_matches_history',None)
        run.write(dest/f'r{i}/record.json',r);paired.append(r)
    status='paired_recovery_failure'
    if all(run.qualification(r) for r in paired):
        if all(r['original_budget_pass'] for r in paired) and selected['status']=='zero_ber_original_budget':status='zero_ber_original_budget'
        elif all(r['wider_budget_pass'] for r in paired):status='zero_ber_wider_budget'
        else:status='paired_budget_failure'
    r=dict(dataset=row['dataset'],method=row['method'],selection_stage=stage,selection_folder=str(folder.relative_to(ROOT)),
           independent_saved_checks=checks,paired=paired,status=status)
    run.write(dest/'verification.json',r);return r

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=6) as pool:
        fs={pool.submit(verify_one,x):(x[0]['dataset'],x[0]['method']) for x in selections()}
        for f in as_completed(fs):
            try:r=f.result();print(json.dumps({k:r[k] for k in ('dataset','method','status')}),flush=True)
            except Exception as e:print(json.dumps(dict(pair=fs[f],verification_error=repr(e))),flush=True)
