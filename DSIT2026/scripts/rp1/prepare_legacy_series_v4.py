"""Reuse D09/D10 original records and frozen rolling Ridge task in v4.

No image/audio/model watermarking. No old artifact is modified. Values are raw
physical observations; old task parameters are reconstructed exactly from the
old fixed clean training design, then saved once for every future evaluation.
"""
from pathlib import Path
from functools import lru_cache
import argparse,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from watermark.benchmark.common import dump,sha256
from watermark.benchmark.datasets import load_dataset
from watermark.benchmark.expansion_tasks import ExpansionTask,regression_metrics
BASE=ROOT/'data/derived/legacy_uniform_v4'
OUT=ROOT/'results/rp1_legacy_uniform_v4/preparation'
PHASES=('train','development','calibration','validation')
OLD_PHASES=('train','development','calibration','test')
CFG=ROOT/'configs/rp1/dataset_expansion_v1/protocol.json'

@lru_cache(None)
def load(folder):
    folder=Path(folder)
    with np.load(folder/'prepared.npz',allow_pickle=False) as f:a=dict(f)
    with np.load(folder/'model.npz',allow_pickle=False) as f:m=dict(f)
    return a,m

def features(a,x):
    return np.column_stack([x[a['task_input_indices']].reshape(len(a['task_target_indices']),-1),a['task_context']])

def prediction(a,m,x):
    f=features(a,x)
    return np.column_stack([np.ones(len(f)),(f-m['mean'])/m['scale']])@m['weights']

def task_constraints(a,x,mask):
    # Only rows used by selected scored targets; no entity/time adjacency inferred.
    inputs=a['task_input_indices'][mask]
    z=x[np.unique(inputs)]
    names=a['field_names'].astype(str).tolist()
    out={'finite':bool(np.isfinite(z).all()),'scored_input_rows':len(z)}
    nonnegative=[i for i,n in enumerate(names) if n not in ('TEMP','DEWP')]
    out['nonnegative_violations']=int((z[:,nonnegative]<0).sum())
    if 'DEWP' in names:
        out['dewpoint_above_temperature']=int((z[:,names.index('DEWP')]>z[:,names.index('TEMP')]).sum())
    return out

def evaluate(dataset_dir,candidate_values=None,phase='validation'):
    a,m=load(str(Path(dataset_dir).resolve()))
    x=a['values'] if candidate_values is None else np.asarray(candidate_values)
    if x.shape!=a['values'].shape or not np.isfinite(x).all():raise ValueError('Candidate shape/finite failure')
    mask=a['split'][a['task_target_indices']]==PHASES.index(phase)
    p=prediction(a,m,x)[mask];y=a['target'][a['task_target_indices'][mask]]
    return {'prediction':p,'metrics':regression_metrics(y,p),'task_constraints':task_constraints(a,x,mask),
            'row_ids':a['row_ids'][a['task_target_indices'][mask]],'target_rows':a['task_target_indices'][mask]}

def prepare(did):
    folder=BASE/did
    if (folder/'metadata.json').exists():
        raise FileExistsError('Prepared dataset already exists; do not overwrite frozen files: '+str(folder))
    cfg=json.loads(CFG.read_text());e=next(e for e in cfg['datasets'] if e['id']==did)
    old=load_dataset(e);task=ExpansionTask(e,old)
    with np.load(ROOT/e['path'],allow_pickle=False) as f:source=dict(f)
    with np.load(ROOT/e['task']['reference_path'],allow_pickle=False) as f:ref=dict(f)
    split=np.array([OLD_PHASES.index(s) for s in source['split']],dtype=np.int8)
    eligible=np.zeros(len(split),bool);eligible[task.targets]=True
    a={'values':ref['physical_values'],'target':ref['labels'],'split':split,'eligible':eligible,
       'field_names':source['column_ids'],'entity':source['entity'],'sample_index':source['time_hours'],
       'time_hours':source['time_hours'],'timestamp':source['time_hours'].astype('datetime64[h]'),
       'row_ids':source['row_ids'],'task_target_indices':task.targets,'task_input_indices':task.inputs,
       'task_context':task.context,'task_lags_hours':np.array(e['task']['lags_hours'])}
    m={'mean':task.mean,'scale':task.std,'weights':task.weights}
    # Existing observed-step differences may be >1 due to missing rows. Explicit
    # entity/time lookup, not array position, defines all temporal relations.
    assert len(set(zip(a['entity'],a['sample_index'])))==len(a['values'])
    for j,lag in enumerate(a['task_lags_hours']):
        assert np.all(a['entity'][task.targets]==a['entity'][task.inputs[:,j]])
        assert np.all(a['sample_index'][task.targets]-a['sample_index'][task.inputs[:,j]]==lag)
        assert np.all(split[task.targets]==split[task.inputs[:,j]])
    assert np.isfinite(a['values']).all()
    legacy_pred=prediction(a,m,task.unmarked)[task.score]
    delta=float(abs(legacy_pred-task.original_prediction).max())
    assert delta<1e-12,delta
    folder.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/'prepared.npz',**a);np.savez_compressed(folder/'model.npz',**m)
    rawhashes=e['source_files'];assert all(sha256(ROOT/p)==h for p,h in rawhashes.items())
    names=a['field_names'].astype(str).tolist();lower={n:0. for n in names if n not in ('TEMP','DEWP')}
    integers=names[4:7] if did=='D09' else []
    old_audit=json.loads((ROOT/'results/rp1_dataset_expansion_v1/preparation'/f'{did}.json').read_text())
    intervals={}
    for i,p in enumerate(PHASES):
        mask=split==i;targetmask=split[task.targets]==i
        intervals[p]={'raw_records':int(mask.sum()),'scored_targets':int(targetmask.sum()),
          'scored_unique_input_records':len(np.unique(task.inputs[targetmask])),
          'entities':len(np.unique(a['entity'][mask])),
          'start':str(a['timestamp'][mask].min()),'end':str(a['timestamp'][mask].max())}
    bounds={n:[lower.get(n),None] for n in names}
    metadata={'dataset_id':did,'name':e['name'],'task_kind':'regression','shape':list(a['values'].shape),
      'dtype':str(a['values'].dtype),'fields':names,'units':source['units'].astype(str).tolist(),
      'sample_interval_seconds':3600,'sequence_length':None,'temporal_view':'raw records with entity/sample_index hour keys; gaps are not adjacent',
      'integer_fields':integers,'constraints':{'bounds':bounds,'lower_bounds':lower,'integer_columns':integers},
      'protected':['target','entity','sample_index','time_hours','timestamp','row_ids','split','task_target_indices','task_input_indices','task_context'],
      'task':('next-hour active power in kW' if did=='D09' else 'next-hour PM2.5 in ug/m3')+' from exact hourly lags 1,2,3,24,48,168, calendar and station context; fixed Ridge inference',
      'model':{'algorithm':'standardized Ridge alpha1','fit':'old clean quantized-physical training records only; exactly reconstructed old weights, not retuned',
         'frozen_legacy_prediction_max_abs_difference':delta,'retrain_during_evaluation':False,
         'model_input_precision':'legacy explicit physical_quantum grid; new raw/repr controls evaluate same frozen weights'},
      'split':{'policy':old_audit['split_policy'],'phase_counts':intervals,'isolation':'target and every lag must belong to same phase and same entity'},
      'support_policy':'all original phase rows; only targets with every registered exact lag are scored; a target label stays original when its observed input row is watermarked',
      'source':{'page':('https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption' if did=='D09' else 'https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data'),
         'files':rawhashes,'selection':old_audit['selection'],'preparation_audit':'results/rp1_dataset_expansion_v1/preparation/'+did+'.json'},
      'legacy_dependencies':{str(CFG.relative_to(ROOT)):sha256(CFG),e['path']:sha256(ROOT/e['path']),e['task']['reference_path']:sha256(ROOT/e['task']['reference_path'])},
      'rcv_reference_field':('Sub_metering_1' if did=='D09' else 'TEMP'),
      'rcv_target_field':('Sub_metering_2' if did=='D09' else 'DEWP'),
      'limitations':['D09 exact-clock-hour minute observations are not hourly means or hourly energy totals.' if did=='D09' else 'D10 only 2015 complete numeric records at all12 stations, not all years.',
          'Missing exact lags exclude that target; no interpolation. Intermediate missing hours do not invalidate a sparse-lag task if every specified lag exists.',
          'Same entities occur across chronological phases; no unseen-entity generalization claim.',
          'Prepared records and model source reused; new representation/detection protocol is a separate version, not pooled old/new repetitions.'],
      'files':{f:sha256(folder/f) for f in ('prepared.npz','model.npz')}}
    dump(folder/'metadata.json',metadata)
    baseline={}
    for i,p in enumerate(PHASES):
        z=evaluate(folder,phase=p);tm=split[task.targets]==i;y=a['target'][task.targets[tm]]
        lag1=a['values'][task.inputs[tm,0],0]
        baseline[p]={'fixed_model':z['metrics'],'persistence_lag1':regression_metrics(y,lag1),
           'train_constant':regression_metrics(y,np.full(len(y),np.mean(task.y[task.fit_rows]))),'task_constraints':z['task_constraints']}
    gaps=[]
    for entity in np.unique(a['entity']):
        ix=np.flatnonzero(a['entity']==entity);dt=np.diff(a['sample_index'][ix]);gaps.append({'entity':str(entity),'records':len(ix),'nonunit_hour_gaps':int((dt!=1).sum()),'max_gap_hours':int(dt.max())})
    verify={'dataset':did,'all_finite':True,'entity_time_unique':True,'all_lags_same_entity_split_exact_time':True,
       'legacy_prediction_replay_max_abs_difference':delta,'phase_counts':intervals,'gaps':gaps,
       'baseline':baseline,'constraints_on_full_input':task_constraints(a,a['values'],np.ones(len(task.targets),bool))}
    dump(OUT/f'{did}_precheck.json',verify)
    (OUT/f'{did}_report.md').write_text(f'# {did} historical numeric time-series preparation v4\n\nOriginal physical rows {len(a["values"])}; fields {len(names)}. No old files changed.\n\n'+json.dumps(verify,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'dataset':did,'shape':a['values'].shape,'validation':baseline['validation'],'phase_counts':intervals}))
    return verify

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['D09','D10','all'],default='all');args=p.parse_args()
    for did in (['D09','D10'] if args.dataset=='all' else [args.dataset]):prepare(did)
