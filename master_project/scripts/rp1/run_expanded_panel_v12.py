#!/usr/bin/env python3
"""v12 additive runner; source-bound reuse and explicit fixed-message negatives."""
import argparse
import os
from pathlib import Path
import traceback
import run_expanded_panel_v9 as base
from run_expanded_panel_v9 import *
import panel_adapters_v12 as adapter

OUT=ROOT/'results/rp1_expanded_panel_v12'
CFG=ROOT/'configs/rp1/expanded_panel_v12/protocol.json'


def points():
    pts=[]
    for bits in (16,64):
        pts.append(dict(id=f'nshgw{bits}',method=adapter.NSHGW,information_bits=bits))
    for bound in (.05,.1):
        pts.append(dict(id=f'ontology_b{int(bound*100)}',method=adapter.ONTOLOGY,information_bits=16,
            bound_C=bound,circle_ticks=5001,rotation_ticks=1,max_iterations=64))
    for tag,strength in [('half',.5),('full',1.)]:
        pts.append(dict(id='medical_'+tag,method=adapter.MEDICAL,information_bits=16,beta_scale=strength,max_frames=1024))
        pts.append(dict(id='physics_'+tag,method=adapter.PHYSICS,information_bits=100,residual_scale=strength,max_patches=512,
            variable_payload=False,independent_message_choices=1,secret_ownership_key=False,
            model_tags=read(OUT/'development/physics_selection.json')['model_tags']))
    selected={b:read(OUT/'development/sion'/b/'selection.json')['selected'] for b in ['daily','weekly']}
    pts.append(dict(id='sion_dev_selected',method=adapter.SION,information_bits=16,product_parameters=selected,
        role='rank-margin+key-whitening development variant; original v11 evidence retained'))
    for bound in (.05,.1):
        pts.append(dict(id=f'energy_bounded_b{int(bound*100)}',method=adapter.ENERGY,information_bits=16,bound_C=bound,max_frames=1024))
    return pts


def configure():
    base.OUT=OUT;base.CFG=CFG;base.adapter=adapter;base.one_configuration=one_configuration


def initialize():
    if CFG.exists():raise FileExistsError('Frozen v12 protocol exists')
    old=read(ROOT/'configs/rp1/expanded_panel_v11/protocol.json')
    for path,h in old['source_sha256'].items():
        if sha(ROOT/path)!=h:raise ValueError('Old source changed '+path)
    files=[Path(__file__),Path(adapter.__file__),ROOT/'src/watermark/literature_v12.py',
           ROOT/'src/watermark/neural_v12.py',ROOT/'scripts/rp1/develop_baselines_v12.py',
           ROOT/'scripts/rp1/refine_physics_v12.py',ROOT/'scripts/rp1/validate_energy_development_v12.py',
           OUT/'source_read_scopes.json',OUT/'design.json']
    files += [f for directory in ['development','training','sources'] for f in (OUT/directory).rglob('*') if f.is_file()]
    for tag in ('physics','energy_b5','energy_b10'):
        for branch in ('daily','weekly'):
            info=read(OUT/'training'/tag/branch/'summary.json')
            assert info['status']=='TRAINED_CUDA'
    reuse={str(p.relative_to(ROOT)):sha(p) for directory in ('rp1_expanded_panel_v9','rp1_expanded_panel_v11')
        for p in (ROOT/'results'/directory).rglob('*') if p.is_file()}
    cfg=dict(old,id='rp1_expanded_panel_v12',created_utc=now(),points=points(),methods=6,combined_methods=23,
        new_methods=4,reused_methods=19,new_configurations=len(points()),
        parameters='Two fixed settings/new method; one Sion variant/product selected only on development; two Energy physical budgets. See design and development records.',
        comparison='MHW/DHW/fixed reconstruction unchanged. Task-informed and Original-equivalent side information separate. Physics fixed100bit model; no variable-message/key-ownership claim.',
        validation='Three embedding draws; r0 twenty null families. Physics uses Original correct-fixed-claim and disjoint wrong-fixed-message claims, not fictitious wrong-key ownership trials.',
        source_sha256={**old['source_sha256'],**{str(p.relative_to(ROOT)):sha(p) for p in files}},
        reused_evidence_sha256=reuse,date_local='2026-10-19',timezone='Asia/Shanghai')
    dump(CFG,cfg);dump(OUT/'protocol.json',cfg)
    dump(OUT/'reuse_verification.json',dict(files=len(reuse),status='HASH_VERIFIED',reused_methods=19,
        interpretation='Old results reused under same source/host/task references; no new old-method repetitions'))
    print('Frozen v12:4 new methods +2 development methods,11 configurations,23-method combined panel',flush=True)


def check_reuse():
    cfg=base.check_sources()
    for path,h in cfg['reused_evidence_sha256'].items():
        if sha(ROOT/path)!=h:raise ValueError('Changed historical evidence '+path)
    return cfg


def one_configuration(p):
    s=base.STATE; x=s['q'].astype(float)*s['scale'];configdir=OUT/s['branch']/p['id'];configdir.mkdir(parents=True,exist_ok=True)
    calibration=calibrate(p,s); threshold=calibration['threshold'];results=[]
    for i in range(s['cfg']['repeats']):
        folder=configdir/f'r{i:03d}'
        if (folder/'metrics.json').exists():
            results.append(read(folder/'metrics.json'));continue
        folder.mkdir(exist_ok=True);started=time.monotonic()
        k=derive(s['root'],s['branch'],'embedding',i)
        payload=derive(s['root'],s['branch'],'message',i)[:max(8,(p['information_bits']+7)//8)]
        if p['method']==adapter.PHYSICS:payload=adapter.neural.FIXED_PAYLOAD
        try:
            floating,side,aux,diag=adapter.embed(x,k,payload,p,s['c'],s['scale'])
            if not np.isfinite(floating).all(): raise ValueError('Nonfinite candidate')
            q=np.rint(floating/s['scale']).astype(np.int64)
            if q.min()<=-32768 or q.max()>=32767: raise ValueError('Native int16 overflow; no clipping')
            z=save_candidate(folder,s['q'],q.astype(np.int16));y=z.astype(float)*s['scale']
            dump(folder/'side.json',side);np.savez_compressed(folder/'aux.npz',**aux)
            # Verify using side information read back from disk, including integer keys.
            side=read(folder/'side.json');aux=dict(np.load(folder/'aux.npz'))
            det=adapter.Detector(p,s['c'],s['scale'],side,aux,x if p['method']=='TabularMark' else None)
            draws=[]
            decoded=det.decode(y,k,label='marked')
            draws.append(dict(stage='positive',host='marked',**evaluate(decoded,payload,p,threshold)))
            original_decoded=det.decode(x,k,label='Original')
            draws.append(dict(stage='correct',host='Original',**evaluate(original_decoded,payload,p,threshold)))
            if p['information_bits']:
                wrong=bytes([payload[0]^128])+payload[1:]
                draws.append(dict(stage='wrong_claim_single_bit',host='marked',**evaluate(decoded,wrong,p,threshold)))
            count=s['cfg']['null_families_r0'] if i==0 else 1
            null=[]
            for j in range(count):
                nk=derive(s['root'],s['branch'],f'null/{i}',j)
                family=[]
                for label,a in [('Original',x),('marked',y)]:
                    if p['method']==adapter.PHYSICS:
                        alternative=derive(s['root'],s['branch'],f'v12/fixed-message-null/{i}',j)[:13]
                        v=evaluate(decoded if label=='marked' else original_decoded,alternative,p,threshold)
                        null_stage='wrong_fixed_message'
                    else:
                        v=evaluate(det.decode(a,nk,label=label,wrong_reference=True),payload,p,threshold)
                        null_stage='wrong_key'
                    family.append(v['accepted']);draws.append(dict(stage=null_stage,host=label,family=j,**v))
                null.append(any(family))
            restored=adapter.restoration(y,k,p,s['c'],s['scale'],side,aux)
            restoration=None if restored is None else bool(np.array_equal(restored,s['q']))
            delta=(z.astype(np.int64)-s['q'].astype(np.int64))*s['scale'];changed=z!=s['q']
            invalid=int(np.count_nonzero((z < (-300 if s['branch']=='daily' else -500)) | (z > (4500 if s['branch']=='daily' else 4000))))
            if s['branch']=='daily':
                tick=z.astype(np.int64)-s['q'].astype(np.int64)
                missing=int(np.count_nonzero(changed&(s['err']<0)))
                violations=int(np.count_nonzero(changed&(s['err']>=0)&(abs(tick)>=s['err'])))
            else:
                missing=int(np.count_nonzero(changed&~np.isfinite(s['sigma'])))
                violations=int(np.count_nonzero(changed&np.isfinite(s['sigma'])&(abs(delta)>=s['sigma'])))
            constraints=not(invalid or missing or violations)
            row=dict(point=p['id'],method=p['method'],branch=s['branch'],repeat=i,status='computed',
                information_bits=p['information_bits'],coded_bits=240 if p['method']=='QIM' else p['information_bits'],
                Original_required=p['method']=='TabularMark',secret_key=p['method']!=adapter.PHYSICS,
                Original_equivalent_side=p['method']==adapter.MEDICAL,
                message_mode='fixed100; one learned message, public sampling' if p['method']==adapter.PHYSICS else 'variable payload',
                label_informed=p['method'] in (adapter.ONTOLOGY,adapter.MEDICAL),
                side_bytes=(folder/'side.json').stat().st_size+(folder/'aux.npz').stat().st_size,
                detected=draws[0]['accepted'],BER=draws[0]['BER'],correct_Original_accept=draws[1]['accepted'],
                null_accepted=sum(null),null_families=len(null),null_upper95=1. if all(null) else float(beta.ppf(.95,sum(null)+1,len(null)-sum(null))),
                input_constraints_met=constraints,invalid_range=invalid,missing_uncertainty_modified=missing,uncertainty_violations=violations,
                input_RMS_C=float(np.sqrt(np.mean(delta*delta))),input_max_C=float(abs(delta).max()),modified_values=int(changed.sum()),
                modified_fraction=float(changed.mean()),restoration_exact=restoration,
                observed_gate=bool(constraints and draws[0]['accepted'] and not draws[1]['accepted'] and not any(null)),
                actual_use_status='not_evaluated_no_sourced_operational_requirement')
            if s['branch']=='daily':row.update(science_score(s,z,folder))
            dump(folder/'detection.json',draws)
            dump(folder/'metadata.json',dict(parameters=p,context=s['c']['context'],key_sha256=hashlib.sha256(k).hexdigest(),
                message_hex=payload.hex() if p['information_bits'] else None,diagnostics=diag,
                packed_sha256=arrhash(z),candidate_file_sha256=sha(folder/'candidate.npz'),side_sha256=sha(folder/'side.json'),aux_sha256=sha(folder/'aux.npz'),
                coordinates_sha256=arrhash(s['c']['indices']),time_sha256=arrhash(s['c']['time_ids']),runtime_s=time.monotonic()-started))
        except Exception as exc:
            row=dict(point=p['id'],method=p['method'],branch=s['branch'],repeat=i,status='runtime_failed',reason=str(exc),traceback=traceback.format_exc())
        dump(folder/'metrics.json',row);results.append(row)
        print(s['branch'],p['id'],i,row['status'],row.get('detected'),round(time.monotonic()-started,2),flush=True)
    return results


configure()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['initialize','embed-daily','embed-weekly','reconstruct']);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--device',default='cuda:0');a=ap.parse_args()
    os.environ['RP1_WM_DEVICE']=a.device
    if a.stage=='initialize':return initialize()
    check_reuse();record=OUT/'execution'/f'{a.stage}.json'
    dump(record,dict(status='RUNNING',pid=os.getpid(),started_utc=now()))
    try:
        if a.stage.startswith('embed-'):base.run_embeddings(a.stage.split('-')[1],a.workers)
        else:base.reconstruct(a.device)
        check_reuse();dump(record,dict(status='COMPLETE',finished_utc=now()))
    except Exception:
        dump(record,dict(status='FAILED',finished_utc=now(),traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
