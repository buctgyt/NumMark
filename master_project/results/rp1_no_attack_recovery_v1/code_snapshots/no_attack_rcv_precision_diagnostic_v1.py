"""Isolate the RCV integer-adaptation error without inventing a new baseline.

Only bypass the wrapper's integer-input gate at decoding; retain the original
group statistic, mapping, message and generated arrays. Float export is a
diagnostic and must not be counted as a budget-qualified configuration.
"""
import csv,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import no_attack_recovery_v1 as run

def core(obj):
    while True:
        if hasattr(obj,'inner'):obj=obj.inner
        elif hasattr(obj,'method') and not isinstance(obj.method,str):obj=obj.method
        else:return obj

if __name__=='__main__':
    rows=[r for r in csv.DictReader(run.INVENTORY.open(encoding='utf-8-sig')) if r['method']=='RCV']
    out=run.OUT/'rcv_precision_diagnostic';records=[]
    for row in rows:
        t=time.monotonic();c,obj,creds=run.construct(row,'validation');key,payload=creds(0)
        import json
        source=ROOT/json.loads(row['source_records'])[0];prior=run.read(source)
        if 'key_hex' in prior:key=bytes.fromhex(prior['key_hex'])
        if 'payload_hex' in prior:payload=bytes.fromhex(prior['payload_hex'])
        proposal,side,diag=obj.embed(c['x'],key,payload)
        # All embedded values are unchanged; only permit continuous coordinates
        # to enter the existing decoder instead of rejecting them at _packed.
        target=core(obj);target._packed=lambda x:np.asarray(x,dtype=float)
        native=run.decode(obj,c,proposal,side,key,payload)
        rounded=run.decode(obj,c,np.rint(proposal),side,key,payload)
        folder=out/row['dataset'];folder.mkdir(parents=True,exist_ok=True)
        physical=(proposal.reshape(c['ticks'].shape)*c['rep'].quantum).astype(c['raw'].dtype)
        np.savez_compressed(folder/'float_candidate.npz',values=physical)
        saved=np.load(folder/'float_candidate.npz',allow_pickle=False)['values']
        restored=(saved/c['rep'].quantum).reshape(c['x'].shape)
        floated=run.decode(obj,c,restored,side,key,payload)
        projected=run.output_array(c,proposal,True)
        old=np.load(source.parent/'candidate.npz',allow_pickle=False)['values']
        match=np.array_equal(projected,old)
        flat=saved.reshape(c['x'].shape);delta=np.abs(restored-c['x'])
        r=dict(dataset=row['dataset'],method='RCV',source=str(source.relative_to(ROOT)),source_sha256=run.sha(source),
            historical_projected_array_matches=match,native_continuous_ber=native['ber'],integer_rounded_ber=rounded['ber'],
            native_dtype_float_export_ber=floated['ber'],native_dtype=str(saved.dtype),
            original_budget_pass=bool((delta<=run.budget(c)+1e-9).all()),
            max_change_ticks=float(delta.max()),nrmse=float(np.sqrt(np.mean(((flat-c['x']*c['rep'].quantum)/np.where(c['rep'].std>0,c['rep'].std,1))**2))),
            output_sha256=run.sha(folder/'float_candidate.npz'),seconds=time.monotonic()-t,
            status='precision_diagnostic_only_not_qualified_baseline',interpretation='same original generated proposal and decoder statistic; integer-gate removed for diagnosis only')
        run.write(folder/'record.json',r);records.append(r);print(row['dataset'],native['ber'],rounded['ber'],floated['ber'],match,flush=True)
    run.write(out/'summary.json',records)
