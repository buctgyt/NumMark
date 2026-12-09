"""Small, prospective parameter selection and disjoint-input confirmation.

Historical implementations/data are read-only. Public source seeds are for
reproducible experiments, not deployment keys. Known 64-bit message verification
uses a calibrated match score; exact recovery and native CRC are separate fields.
"""
from pathlib import Path
from functools import lru_cache
import argparse, hashlib, json, sys, time
import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src'), str(ROOT/'scripts/rp1')]
from scripts.rp1 import selection_study_common_v1 as u
from scripts.rp1 import scientific_expansion_v3 as sci, legacy_uniform_v4 as old
from scripts.rp1 import covertype_expansion_v1 as forest, prepare_covertype_v1 as cover
from scripts.rp1 import daily_mhw_dhw_v1 as daily
from watermark.benchmark import numerical_timeseries_v1 as ts
from watermark.benchmark.domain_methods_v5 import HGW
from watermark.benchmark.parameter_tradeoff_v1 import atbam
from watermark.benchmark.runner import detect_case
from watermark.benchmark.methods import evaluate_claim
from watermark.benchmark.detection_protocol import upper_binomial
from watermark.benchmark.common import legacy

OUT=ROOT/'results/rp1_fair_validation_v1'
REPORT=ROOT/'reports/rp1_fair_validation_v1'
CFG=ROOT/'configs/rp1/fair_validation_v1/protocol.json'
METHODS=('HGW','NSHGW','SCPW','QIM','ATBaM-adapted')
GRID={'HGW':['A','B'],'NSHGW':['fixed'],'SCPW':[.03,.1,.3],
      'QIM':[2,5,10],'ATBaM-adapted':[1,2,4]}
DEFAULT={'HGW':'A','NSHGW':'fixed','SCPW':.1,'QIM':10,'ATBaM-adapted':1}
DATASETS=('D15','D04','D24')
STAGES=('development','calibration','validation_A','validation_B')

def seed(*p):
    return hashlib.sha256(json.dumps(['fair-validation-v1',*p],separators=(',',':')).encode()).digest()
def rng(*p):return np.random.default_rng(int.from_bytes(seed(*p)[:8],'big'))
def credentials(d,stage,r):return seed(d,stage,r,'key'),seed(d,stage,r,'message')[:8]
def input_path(d,stage):return OUT/'inputs'/d/(stage+'.npz')
def record_path(d,m,v,stage,r=0):return OUT/'execution'/d/m/str(v)/stage/f'r{r}'/'record.json'

@lru_cache(None)
def source(d):
    if d=='D15':return sci.load(d)
    if d=='D04':return old.load(d)
    return forest.data(d)

@lru_cache(None)
def training(d):
    if d=='D15':return sci.training(d)
    if d=='D04':return old.training(d)
    return forest.training(d)

@lru_cache(None)
def model(d):return dict(np.load(u.data_dir(d)/'model.npz',allow_pickle=False))

def partition_hydraulic(a):
    """Partition held-out configuration groups, never individual adjacent cycles."""
    idx=np.flatnonzero((a['split']==3)&a['eligible']);groups=a['configuration_group']
    parts=[[],[]];counts=np.zeros((2,3),int);classes=np.unique(a['target'])
    gg=sorted(np.unique(groups[idx]),key=lambda g:seed('hydraulic-validation-group',int(g)))
    for g in gg:
        ii=idx[groups[idx]==g];label=np.searchsorted(classes,a['target'][ii[0]])
        assert len(np.unique(a['target'][ii]))==1
        dest=min(range(2),key=lambda b:(counts[b,label],sum(len(q) for q in parts[b]),b))
        parts[dest].append(ii);counts[dest,label]+=len(ii)
    return [np.concatenate(p) for p in parts]

def ordered(pool,*tag):return np.asarray(pool)[rng(*tag).permutation(len(pool))]

def save_input(d,stage,arrays,receipt):
    p=input_path(d,stage);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise FileExistsError(p)
    np.savez_compressed(p,**arrays)
    u.write(p.with_suffix('.json'),dict(dataset=d,stage=stage,shape=list(arrays['values'].shape),
        input_sha256=u.sha(p),**receipt))

def prepare_inputs():
    for d in DATASETS:
        a,meta=source(d)
        if all(input_path(d,s).exists() for s in STAGES):continue
        if any(input_path(d,s).exists() for s in STAGES):raise RuntimeError('Partial prepared inputs; inspect before continuing')
        if d=='D04':
            full=np.load(ROOT/'results/rp1_daily_mhw_dhw_v1/original_packed.npy',mmap_mode='r')
            dates=np.load(ROOT/'results/rp1_daily_mhw_dhw_v1/dates.npy')
            scale=meta['native_quantum'][0];cell_ids=np.arange(932);regions=a['region_id']
            banks={r:ordered(cell_ids[regions==r],d,'spatial-bank',int(r)) for r in np.unique(regions)}
            assert len(banks)==4 and all(len(b)>=64 for b in banks.values())
            for stage in STAGES:
                year={'development':2014,'calibration':2017,'validation_A':2020,'validation_B':2020}[stage]
                offset=32 if stage=='validation_B' else 0
                cells=np.sort(np.concatenate([b[offset:offset+16] for b in banks.values()]))
                other=np.sort(np.concatenate([b[offset+16:offset+32] for b in banks.values()]))
                start=np.datetime64(f'{year}-01-01')-np.timedelta64(90,'D')
                end=np.datetime64(f'{year+1}-01-01')+np.timedelta64(9,'D')
                ti=np.flatnonzero((dates>=start)&(dates<end));dd=dates[ti]
                score=(dd>=np.datetime64(f'{year}-01-01'))&(dd<np.datetime64(f'{year+1}-01-01'))
                assert len(ti) in (464,465) and score.sum() in (365,366)
                raw=(np.asarray(full[np.ix_(ti,cells)],float).T*scale)[...,None]
                neg=(np.asarray(full[np.ix_(ti,other)],float).T*scale)[...,None]
                save_input(d,stage,dict(values=raw,other=neg,indices=cells,other_indices=other,dates=dd,
                    score_mask=score,row_ids=np.array([f'OISST/{year}/cell/{i}' for i in cells]),
                    group_ids=cells,field_names=a['field_names']),
                    dict(year=year,scoring_days=int(score.sum()),input_rule='16 cells per fixed region; hash order before outcomes',
                    independence='2020 scoring year disjoint from2014 selection and2017 calibration; A/B disjoint cells; same regional data source; spatial correlation remains',
                    source='results/rp1_daily_mhw_dhw_v1/original_packed.npy'))
        else:
            n=80 if d=='D15' else 512
            val_parts=partition_hydraulic(a) if d=='D15' else None
            exclusions=set()
            if d=='D24':
                oldc=forest.context(d,'validation');exclusions=set(oldc['idx'])|set(oldc['neg'])
                vp=np.array([i for i in np.flatnonzero(a['split']==3) if int(i) not in exclusions])
                vo=ordered(vp,d,'new-validation');val_parts=[vo[:n],vo[n:2*n]]
            for j,stage in enumerate(STAGES):
                if stage.startswith('validation'):
                    pool=val_parts[0 if stage=='validation_A' else 1]
                else:pool=np.flatnonzero((a['split']==(1 if stage=='development' else 2))&a['eligible'])
                if len(pool)<n:raise ValueError((d,stage,'insufficient groups',len(pool),n))
                ix=np.sort(ordered(pool,d,stage,'positive')[:n])
                if d=='D15':
                    # Disjoint negative inputs come from the original training pool;
                    # never reused as positive selection/calibration/validation inputs.
                    negpool=np.flatnonzero((a['split']==0)&a['eligible'])
                    no=ordered(negpool,d,'other-bank');ni=np.sort(no[j*n:(j+1)*n])
                else:
                    code=3 if stage.startswith('validation') else (1 if stage=='development' else 2)
                    pool=np.flatnonzero(a['split']==code)
                    blocked=set(ix)|exclusions
                    if stage.startswith('validation'):blocked|=set(val_parts[0])|set(val_parts[1])
                    pool=np.array([i for i in pool if int(i) not in blocked]);ni=np.sort(ordered(pool,d,stage,'other')[:n])
                arrays=dict(values=a['values'][ix],other=a['values'][ni],indices=ix,other_indices=ni,
                    row_ids=a['row_ids'][ix],field_names=a['field_names'],target=a['target'][ix],
                    group_ids=a['configuration_group' if d=='D15' else 'group_ids'][ix])
                if d=='D24':arrays['protected']=a['protected'][ix]
                save_input(d,stage,arrays,dict(source=u.rel(u.data_dir(d)/'prepared.npz'),
                    independence=('A/B disjoint operating-configuration groups; disjoint from training/development/calibration; same apparatus; validation records previously used in project' if d=='D15' else
                    'A/B disjoint records; disjoint from old512-row robustness support and its other-data control; same source and frozen split; not new region'),
                    negative_scope='different-content control under the positive public IDs; not a population false-positive estimate'))

def prepare():
    if CFG.exists():return check_protocol()
    prepare_inputs()
    paths=set()
    for d in DATASETS:
        paths.update(u.data_dir(d)/f for f in ('prepared.npz','model.npz','metadata.json'))
        paths.update(input_path(d,s) for s in STAGES)
    paths.update((ROOT/'src/watermark').rglob('*.py'))
    paths.update((ROOT/'SciWaterBench/owb').glob('*.py'))
    paths.update((ROOT/'SciWaterBench/owb').glob('*.so'))
    paths.update(ROOT/'scripts/rp1'/p for p in ['three_adapted_methods_v4.py','daily_mhw_dhw_v1.py',
        'prepare_covertype_v1.py','scientific_expansion_v3.py','legacy_uniform_v4.py','covertype_expansion_v1.py'])
    paths.update(ROOT/'results/rp1_daily_mhw_dhw_v1'/p for p in ['original_packed.npy','dates.npy'])
    protocol=dict(version='fair-validation-v1',date='2026-11-01',methods=METHODS,grid=GRID,default=DEFAULT,
        search_budget='at most3 predeclared settings/method/dataset; HGW has2 genuine profiles; NSHGW has1 exposed setting; no artificial parameter replication',
        input_rows={'D15':80,'D04':64,'D24':512},message='same pseudorandom64 information bits and secret key across methods within each stage/replicate; native encoding differs',
        budget='fixed per-field min(10,floor(.01 training SD / registered quantum)); native algorithm parameter never changes external budget',
        calibration=dict(credentials=2,wrong_families_per_credential=39,threshold='nextafter(max of calibration unmarked/different-content/wrong-key-on-clean-and-marked/wrong-message scores,+infinity)'),
        selection=dict(input='development only',wrong_families=19,rule='first require fields/budget, positive above calibrated threshold, unmarked/different rejected and zero observed wrong-family accepts; choose lexicographic nonnegative task loss, probability change (classification) or DHW RMSE (OISST), NRMSE, BER, predeclared index; if none qualifies retain diagnostic fallback using same declared rank',
            task_objective='classification: max(0,macro-F1 loss in percentage points), then mean absolute class-probability change; OISST: MHW membership disagreement, then DHW RMSE',
            scope='task-aware external parameter selection; algorithms do not receive held-out labels; search/calibration negative counts differ explicitly'),
        validation=dict(inputs=2,credentials_per_input=1,wrong_families=99,upper95_target=.05,
            configs='selected and default on identical input/key/message; identical settings deduplicated; no retuning on held-out outputs'),
        detection='known-message match-score verification; valid decode and score>=threshold; exact64bit recovery and native CRC separate, not hidden requirements',
        scientific_scope='fixed historical MHW and OISST-adapted DHW; all366 days of2020 scored, finite90-day prehistory and9-day postcontext; no universal usability threshold',
        robustness='Forest only: selected/default QIM and ATBaM; deletion/update at10% and50%,30 paired seeds; same remaining IDs/labels; clean and watermarked absolute task scores; failed baselines diagnostic only',
        limitations=['input-size/auxiliary-information/native-coding differences explicit','historical comparisons not overwritten','no claim of fresh never-inspected data for Hydraulic','conditional wrong-family rates, not deployment security assurance'],
        sources={u.rel(p):u.sha(p) for p in sorted(paths)},execution_source_initial=u.sha(Path(__file__)))
    u.write(CFG,protocol);print('PREPARED',u.rel(CFG),flush=True);return protocol

def check_protocol():
    p=u.read(CFG)
    for f,h in p['sources'].items():assert u.sha(ROOT/f)==h,f
    return p

@lru_cache(None)
def context(d,stage):
    a=dict(np.load(input_path(d,stage),allow_pickle=False));rep,fit,ints,lo,hi=training(d)
    raw=a['values'];ticks=rep.encode(raw);represented=rep.decode(ticks).astype(raw.dtype)
    x=ticks.reshape(-1,raw.shape[-1]);inner=int(np.prod(raw.shape[1:-1])) if raw.ndim>2 else 1
    ids=np.array([f'{rid}/{j}' for rid in a['row_ids'] for j in range(inner)])
    return dict(d=d,stage=stage,a=a,rep=rep,fit=fit,lo=lo,hi=hi,raw=raw,x=x,
        represented=represented,shape=raw.shape,seq=raw.shape[1] if raw.ndim==3 else None,
        ids=ids,other=rep.encode(a['other']).reshape(x.shape),names=a['field_names'].astype(str).tolist())

class HGWProfile(HGW):
    def __init__(self,x,tag,profile):
        super().__init__(x,tag);self.p['profile']=profile
    def embed(self,x,key,payload):
        y,s,diag=self.core.embed(np.rint(x.ravel()[self.ix]).astype(np.int64),self.pk,payload,key,profile=self.p['profile'])
        out=x.copy();out.ravel()[self.ix]=y;s['range_role']='generic engineered ticks, not Celsius';s.pop('scale_celsius',None)
        return out,s,dict(diag,range_adaptation='same sparse histogram core; native A/B profile exposed')

def instance(m,v,c,ids=None,x=None):
    x=c['x'] if x is None else x;ids=c['ids'] if ids is None else ids
    tag=c['d']+'/fair-validation-v1' # Fixed across phases; no data values in tag.
    if m=='HGW':return HGWProfile(x,tag,v)
    if m=='ATBaM-adapted':return atbam(ids,int(v),0)
    obj=old.make_method(m,x,ids,c['names'],tag,c['fit'],source(c['d'])[1],budget_ticks=10,sequence_length=c['seq'])
    if m=='QIM':obj.p['strength']=float(v)
    if m=='SCPW':obj.p['residual_fraction']=float(v)
    return obj

def decode(obj,c,x,side,k,p):return detect_case(obj,c['x'],x,side,k,p)

def native_proposal(obj,c,z,side,k,p):
    if obj.name!='SCPW':return decode(obj,c,z,side,k,p)
    # Audit the original float proposal using exactly the native parity/vote rule.
    # Formal saved-input decoding still uses the unchanged integer adapter.
    ad=legacy('three_adapted_methods_v4');votes=np.zeros((64,2),int)
    for (_,ix),ss in zip(obj.method.blocks,side['blocks']):
        v=z.ravel()[ix];values=v[:,1:v.shape[1]//2*2:2].ravel()
        g=ad.mod_hash(ad.hashes(ad.keyed(k,f'SCPW/group/{ss["salt"]}'),ss['context'],np.arange(len(values),dtype=np.uint64)),64)
        bb=ad.bits_of(values,1.)
        for b in (0,1):votes[:,b]+=np.bincount(g[bb==b],minlength=64)
    bits=np.where(votes[:,0]==votes[:,1],-1,(votes[:,1]>votes[:,0]).astype(int))
    return evaluate_claim(dict(bits=bits.tolist(),valid=True),p)

def scientific(c,values):
    a=c['a'];mod=model('D04');cells=a['indices'];score=a['score_mask'];dates=a['dates'];x=values[...,0].T
    membership,category,events=daily.mhw_events(dates,x,mod['seasonal'][:,cells],mod['threshold'][:,cells])
    _,dhw,level,level7=daily.dhw_metrics(x,mod['mmm'][cells])
    pred=np.stack([membership[score].T,category[score].T,dhw[score].T,level[score].T,level7[score].T],axis=-1).astype(float)
    first,last=str(dates[score][0]),str(dates[score][-1])
    events=[e for e in events if e['start']<=last and e['end']>=first]
    return pred,events

def predict(c,values):
    d=c['d'];a=c['a'];mod=model(d)
    if d=='D04':return scientific(c,values)
    if d=='D15':
        feat=ts.sequence_features(values);logits=np.c_[np.ones(len(values)),(feat-mod['mean'])/mod['scale']]@mod['weights']
        return softmax(logits,axis=1)
    return cover.predict(values,a['protected'],mod)

def classification_metrics(c,prob):
    if c['d']=='D24':return cover.metrics(c['a']['target'],prob)
    classes=model(c['d'])['classes'];y=c['a']['target'];pred=classes[prob.argmax(1)]
    r=ts.class_metrics(y,pred,classes);yi=np.searchsorted(classes,y)
    r['log_loss']=float(-np.log(np.maximum(prob[np.arange(len(y)),yi],1e-300)).mean())
    r['class_counts']=[int(np.sum(y==v)) for v in classes];return r

@lru_cache(None)
def control(d,stage):
    c=context(d,stage);raw=predict(c,c['raw']);clean=predict(c,c['represented'])
    return raw,clean

def task(c,values):
    d=c['d'];raw,clean=control(d,c['stage']);changed=predict(c,values)
    if d=='D04':
        before,be=clean;after,ae=changed;delta=after-before
        dates=c['a']['dates'][c['a']['score_mask']]
        cat=daily.compare_catalog(be,ae,str(dates[0]),str(dates[-1]))[0]
        r=dict(mhw_changed_cell_days=int(np.count_nonzero(delta[...,0])),mhw_scored_cell_days=int(delta[...,0].size),
            mhw_changed_fraction=float(np.mean(delta[...,0]!=0)),mhw_category_changed=int(np.count_nonzero(delta[...,1])),
            dhw_rmse=float(np.sqrt(np.mean(delta[...,2]**2))),dhw_max_change=float(abs(delta[...,2]).max()),
            heat_level_changed=int(np.count_nonzero(delta[...,3])),mhw_before=int(before[...,0].sum()),mhw_after=int(after[...,0].sum()),
            clean_mean_dhw=float(before[...,2].mean()),marked_mean_dhw=float(after[...,2].mean()),
            catalog=cat,representation_output_max=float(np.max(abs(clean[0]-raw[0]))))
        _,_,doy=daily.calendar(c['a']['dates']);threshold=model(d)['threshold'][doy][:,c['a']['indices']].T
        near=abs(c['represented'][...,0]-threshold)
        bound=float(np.max(np.minimum(10,np.floor(.01*c['rep'].std/c['rep'].quantum+1e-10))*c['rep'].quantum))
        r['raw_threshold_crossings']=int(np.count_nonzero((c['represented'][...,0]>threshold)!=(values[...,0]>threshold)))
        r['mhw_changes_near_point_threshold']=int(np.count_nonzero((delta[...,0]!=0)&(near[:,c['a']['score_mask']]<=bound+1e-9)))
        r['point_threshold_near_definition_C']=bound
        return r,after
    cm=classification_metrics(c,clean);mm=classification_metrics(c,changed);rm=classification_metrics(c,raw)
    return dict(clean=cm,marked=mm,raw=rm,task_loss_pp=100*(cm['macro_f1']-mm['macro_f1']),
        label_changes=int(np.count_nonzero(changed.argmax(1)!=clean.argmax(1))),
        probability_mae=float(np.mean(abs(changed-clean))),probability_max=float(abs(changed-clean).max()),
        representation_label_changes=int(np.count_nonzero(raw.argmax(1)!=clean.argmax(1)))),changed

def run_record(d,m,v,stage,r=0):
    dest=record_path(d,m,v,stage,r)
    if dest.exists():
        rec=u.read(dest);assert rec['protocol_sha256']==u.sha(CFG);return rec
    c=context(d,stage);obj=instance(m,v,c);k,p=credentials(d,stage,r);rep=c['rep'];x=c['x']
    t=time.perf_counter();proposal,side,diag=obj.embed(x,k,p);elapsed=time.perf_counter()-t
    native=native_proposal(obj,c,proposal,side,k,p)
    rounded=np.rint(proposal);rounded_detection=decode(obj,c,rounded,side,k,p)
    t=time.perf_counter();projected=rep.project(proposal,x,10)
    candidate=rep.decode(projected.reshape(c['shape'])).astype(c['raw'].dtype)
    post_seconds=time.perf_counter()-t;dest.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest.parent/'candidate.npz',values=candidate)
    u.write(dest.parent/'side.json',side)
    candidate=np.load(dest.parent/'candidate.npz')['values'];y=rep.encode(candidate).reshape(x.shape)
    t=time.perf_counter();positive=decode(obj,c,y,side,k,p);detect_seconds=time.perf_counter()-t
    clean=decode(obj,c,x,side,k,p);other=decode(obj,c,c['other'],side,k,p)
    n=39 if stage=='calibration' else (19 if stage=='development' else 99)
    null=[]
    for j in range(n):
        bk=seed(d,stage,r,j,'wrong-key');bp=np.unpackbits(np.frombuffer(seed(d,stage,r,j,'wrong-message')[:8],np.uint8))
        ds=[decode(obj,c,z,side,bk,p) for z in (x,y)]
        scores=[a['score'] for a in ds];wrong_message=float(np.mean(np.asarray(positive['bits'])==bp))
        null.append(dict(family=j,wrong_clean=scores[0],wrong_marked=scores[1],wrong_message=wrong_message,
            score=max(*scores,wrong_message)))
    bound=np.minimum(10,np.floor(.01*rep.std/rep.quantum+1e-10));delta=candidate-c['represented']
    fields=bool(np.isfinite(candidate).all() and (candidate>=c['lo']).all() and (candidate<=c['hi']).all())
    data=dict(dataset=d,method=m,value=v,stage=stage,credential=r,positive=positive,unmarked=clean,other=other,
        null_trials=null,native_proposal_detection=native,rounded_unbounded_detection=rounded_detection,
        proposal_noninteger_cells=int(np.count_nonzero(proposal!=rounded)),budget_projection_changed_cells=int(np.count_nonzero(projected!=rounded)),
        proposal_violation_cells=int(np.count_nonzero(abs(rounded-x)>bound+1e-9)),
        max_budget_ticks=bound,budget_pass=bool(np.all(abs(y-x)<=bound+1e-9)),field_pass=fields,
        nrmse=float(np.sqrt(np.mean((delta/rep.std)**2))),rmse=float(np.sqrt(np.mean(delta**2))),
        changed_fraction=float(np.mean(delta!=0)),max_abs=float(abs(delta).max()),
        time_difference_nrmse=float(np.sqrt(np.mean((np.diff(delta,axis=1)/rep.std)**2))) if delta.ndim==3 else None,
        side_bytes=(dest.parent/'side.json').stat().st_size,public_id_bytes=sum(len(s.encode()) for s in c['ids']),
        information_bits=64,coded_bits=240 if m=='QIM' else 64,auxiliary_role=obj.capability,
        parameters=obj.p,diagnostics=diag,embed_seconds=elapsed,postprocess_seconds=post_seconds,detect_seconds=detect_seconds,
        input_sha256=u.sha(input_path(d,stage)),candidate_sha256=u.sha(dest.parent/'candidate.npz'),
        side_sha256=u.sha(dest.parent/'side.json'),payload_sha256=hashlib.sha256(p).hexdigest(),
        protocol_sha256=u.sha(CFG),execution_source_sha256=u.sha(Path(__file__)))
    if stage!='calibration':
        data['task'],prediction=task(c,candidate);np.savez_compressed(dest.parent/'prediction.npz',prediction=prediction)
        threshold=get_threshold(d,m,v);wrong=sum(t['score']>=threshold for t in null)
        data['threshold']=threshold;data['wrong_count']=wrong;data['wrong_n']=n;data['wrong_upper95']=upper_binomial(wrong,n)
        data['positive_detected']=bool(positive['valid'] and positive['score']>=threshold)
        data['negative_controls_rejected']=bool(clean['score']<threshold and other['score']<threshold)
        data['eligible']=bool(fields and data['budget_pass'] and data['positive_detected'] and data['negative_controls_rejected'] and
            (wrong==0 if stage=='development' else data['wrong_upper95']<=.05))
    u.write(dest,data)
    print('RUN',d,m,v,stage,r,'score',positive['score'],'eligible',data.get('eligible'),'seconds',round(elapsed,2),flush=True)
    return data

def get_threshold(d,m,v):
    cal=[u.read(record_path(d,m,v,'calibration',r)) for r in range(2)]
    scores=[s for a in cal for s in [a['unmarked']['score'],a['other']['score']]+[z['score'] for z in a['null_trials']]]
    return float(np.nextafter(max(scores),np.inf))

def search(d):
    for m in METHODS:
        for v in GRID[m]:
            for r in range(2):run_record(d,m,v,'calibration',r)
            run_record(d,m,v,'development')

def rank(rec,index):
    t=rec['task']
    if rec['dataset']=='D04':loss=(t['mhw_changed_fraction'],t['dhw_rmse'])
    else:loss=(max(0,t['task_loss_pp']),t['probability_mae'])
    return (not rec['eligible'],*loss,rec['nrmse'],rec['positive']['message_ber'],index)

def select():
    dest=OUT/'selection.json'
    if dest.exists():return u.read(dest)
    selected=[]
    for d in DATASETS:
        for m in METHODS:
            records=[u.read(record_path(d,m,v,'development')) for v in GRID[m]]
            ix=min(range(len(records)),key=lambda i:rank(records[i],i));best=records[ix]
            selected.append(dict(dataset=d,method=m,selected=best['value'],default=DEFAULT[m],development_eligible=best['eligible'],
                candidates=[dict(value=r['value'],rank=rank(r,i),source=u.rel(record_path(d,m,r['value'],'development')),
                    source_sha256=u.sha(record_path(d,m,r['value'],'development'))) for i,r in enumerate(records)]))
    data=dict(protocol_sha256=u.sha(CFG),selected=selected,validation_files_existing=list(map(str,(OUT/'execution').glob('*/*/*/validation_*/r0/record.json'))))
    assert not data['validation_files_existing'],'Selection must precede validation'
    u.write(dest,data);print('SELECTION_FROZEN',len(selected),flush=True);return data

def validate(d):
    selected=u.read(OUT/'selection.json')
    for item in selected['selected']:
        if item['dataset']!=d:continue
        for v in dict.fromkeys([item['selected'],item['default']]):
            for stage in ('validation_A','validation_B'):run_record(d,item['method'],v,stage)

def attack():
    d='D24';selected=u.read(OUT/'selection.json')
    for item in selected['selected']:
        m=item['method']
        if item['dataset']!=d or m not in ('QIM','ATBaM-adapted'):continue
        for v in dict.fromkeys([item['selected'],item['default']]):
            for stage in ('validation_A','validation_B'):
                dest=record_path(d,m,v,stage).parent/'attacks.json'
                if dest.exists():continue
                c=context(d,stage);rec=u.read(record_path(d,m,v,stage));k,p=credentials(d,stage,0)
                candidate=np.load(dest.parent/'candidate.npz')['values'];side=u.read(dest.parent/'side.json')
                clean=c['represented'];a=c['a'];rep=c['rep'];n=len(clean);rows=[]
                for mode in ('delete','update'):
                    for level in (10,50):
                        for r in range(30):
                            pos=rng('attack',stage,r,'positions').permutation(n)[:int(n*level/100)]
                            yc,ym=clean.copy(),candidate.copy();keep=np.arange(n)
                            if mode=='delete':keep=np.flatnonzero(~np.isin(keep,pos));yc,ym=yc[keep],ym[keep]
                            else:
                                donor=rng('attack',stage,r,'donor').permutation(n);yc[pos]=ym[pos]=a['other'][donor[pos]]
                            cc=dict(c,a=dict(a,target=a['target'][keep],protected=a['protected'][keep]),ids=c['ids'][keep],seq=None)
                            obj=instance(m,v,c,ids=cc['ids'],x=rep.encode(yc))
                            wm=decode(obj,c,rep.encode(ym),side,k,p);uc=decode(obj,c,rep.encode(yc),side,k,p)
                            bk=seed('attack',stage,r,'wrong-key');wp=seed('attack',stage,r,'wrong-message')[:8]
                            wrong=max(decode(obj,c,rep.encode(ym),side,bk,p)['score'],decode(obj,c,rep.encode(yc),side,bk,p)['score'],
                                float(np.mean(np.asarray(wm['bits'])==np.unpackbits(np.frombuffer(wp,np.uint8)))))
                            pc=predict(cc,yc);pm=predict(cc,ym);mc=classification_metrics(cc,pc);mm=classification_metrics(cc,pm)
                            rows.append(dict(attack=mode,level=level,seed=r,retained_rows=len(keep),detected=wm['score']>=rec['threshold'],
                                score=wm['score'],ber=wm['message_ber'],clean_accepted=uc['score']>=rec['threshold'],wrong_accepted=wrong>=rec['threshold'],
                                clean_f1=mc['macro_f1'],marked_f1=mm['macro_f1'],task_loss_pp=100*(mc['macro_f1']-mm['macro_f1']),
                                clean_logloss=mc['log_loss'],marked_logloss=mm['log_loss'],label_changes=int(np.count_nonzero(pc.argmax(1)!=pm.argmax(1))),
                                input_sha256=u.fingerprint(ym)))
                u.write(dest,dict(dataset=d,method=m,value=v,stage=stage,baseline_eligible=rec['eligible'],
                    threshold=rec['threshold'],source_sha256=u.sha(record_path(d,m,v,stage)),observations=rows))
                print('ATTACK',m,v,stage,len(rows),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','search','select','validate','attack']);p.add_argument('--dataset',choices=DATASETS)
    args=p.parse_args()
    if args.action=='prepare':prepare();return
    check_protocol()
    if args.action=='search':search(args.dataset)
    elif args.action=='select':select()
    elif args.action=='validate':validate(args.dataset)
    else:attack()

if __name__=='__main__':main()
