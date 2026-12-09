"""PTB-XL v1.0.3 numeric ECG preparation and frozen multilabel task.

No ECG image rendering, audio conversion, or demographic predictors. WFDB16
decoding is checked against each official header's initial sample and checksum.
"""
from pathlib import Path
import argparse, ast, csv, hashlib, io, json, re, sys, zipfile, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

ROOT=Path(__file__).resolve().parents[2]
RAW=ROOT/'data/raw/scientific_expansion_v3/ptbxl'
DATA=ROOT/'data/derived/scientific_expansion_v3/D20'
OUT=ROOT/'results/rp1_scientific_expansion_v3/ptbxl'
CLASSES=['NORM','MI','STTC','CD','HYP']
PHASES={'train':0,'development':1,'calibration':2,'validation':3}
URL='https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip'
S3='https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3/'

def download_official():
    """Official anonymous S3 mirror, low-frequency records only; resumable files."""
    import requests
    local=threading.local();source=RAW/'official_files';source.mkdir(parents=True,exist_ok=True)
    def get(name):
        path=source/name
        if path.exists():return path
        if not hasattr(local,'session'):local.session=requests.Session()
        for attempt in range(4):
            try:
                response=local.session.get(S3+name,timeout=(30,60));response.raise_for_status()
                body=response.content
                if name.endswith('.dat') and len(body)!=24000:raise ValueError('Unexpected WFDB byte count')
                path.parent.mkdir(parents=True,exist_ok=True)
                tmp=path.with_suffix(path.suffix+'.part');tmp.write_bytes(body);tmp.replace(path)
                return path
            except Exception:
                if attempt==3:raise
                time.sleep(1+attempt)
    metadata=('ptbxl_database.csv','scp_statements.csv','LICENSE.txt','SHA256SUMS.txt','example_physionet.py')
    with ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(get,metadata))
    rows=list(csv.DictReader((source/'ptbxl_database.csv').open()))
    def record(row):
        for suffix in ('.dat','.hea'):get(row['filename_lr']+suffix)
    with ThreadPoolExecutor(max_workers=32) as pool:
        futures=[pool.submit(record,row) for row in rows]
        for i,f in enumerate(as_completed(futures)):
            f.result()
            if (i+1)%1000==0:print('downloaded records',i+1,'/',len(rows),flush=True)
    write(RAW/'download_complete.json',dict(source=S3,records=len(rows),metadata_files=list(metadata)))

class LocalArchive:
    def __init__(self):self.directory=RAW/'official_files'
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def namelist(self):return ['ptbxl_database.csv']
    def read(self,name):return (self.directory/name).read_bytes()

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def decode_signal(header,blob):
    lines=header.strip().splitlines(); record=lines[0].split()
    assert int(record[1])==12 and float(record[2])==100 and int(record[3])==1000
    digital=np.frombuffer(blob,dtype='<i2').reshape(1000,12)
    gains=[];zeros=[];names=[]
    for j,line in enumerate(lines[1:13]):
        tokens=line.split();assert tokens[1]=='16'
        match=re.fullmatch(r'([0-9.]+)\((-?[0-9]+)\)/mV',tokens[2]);assert match
        gain,zero=float(match[1]),int(match[2]);assert gain>0
        assert int(digital[0,j])==int(tokens[5])
        assert int(digital[:,j].astype(np.int64).sum())%65536==int(tokens[6])%65536
        assert not np.any(digital[:,j]==-32768),'WFDB missing-sample sentinel'
        gains.append(gain);zeros.append(zero);names.append(tokens[-1])
    physical=((digital.astype(np.float64)-np.array(zeros))/np.array(gains)).astype(np.float32)
    return physical,names,gains,zeros

def features(values):
    """Fixed per-lead amplitude, derivative, frequency and lag descriptors."""
    a=np.asarray(values,dtype=np.float64)
    if a.ndim!=3 or a.shape[1:]!=(1000,12) or not np.isfinite(a).all():raise ValueError('Expected finite n×1000×12 mV')
    parts=[]
    for start in range(0,len(a),256):
        x=a[start:start+256]; centered=x-x.mean(1,keepdims=True)
        std=x.std(1);var=np.mean(centered**2,axis=1);diff=np.diff(x,axis=1)
        q=np.quantile(x,[.01,.05,.25,.5,.75,.95,.99],axis=1).transpose(1,0,2)
        stats=[x.mean(1),std,np.sqrt(np.mean(x*x,1)),x.min(1),x.max(1),
               np.mean(abs(x),1),np.mean(abs(diff),1),np.sqrt(np.mean(diff**2,1)),
               np.mean((centered[:,1:]>0)!=(centered[:,:-1]>0),1)]
        stats.extend(q[:,j] for j in range(q.shape[1]))
        denom=np.maximum(var,1e-20)
        for lag in (1,5,10,20,50,100):stats.append(np.mean(centered[:,lag:]*centered[:,:-lag],axis=1)/denom)
        spectrum=abs(np.fft.rfft(centered*np.hanning(1000)[None,:,None],axis=1))**2
        freq=np.fft.rfftfreq(1000,.01);total=np.maximum(spectrum.sum(1),1e-20)
        for lo,hi in ((0,.5),(.5,3),(3,8),(8,15),(15,30),(30,50.01)):
            stats.append(spectrum[:,(freq>=lo)&(freq<hi)].sum(1)/total)
        parts.append(np.concatenate(stats,axis=1))
    return np.concatenate(parts) if parts else np.empty((0,336))

def fit_model(x,y):
    mean=x.mean(0);sd=x.std(0);sd[sd<1e-12]=1
    z=np.c_[np.ones(len(x)),(x-mean)/sd];weights=[];diagnostics=[]
    penalty=np.r_[0.,np.ones(x.shape[1])]
    for j in range(y.shape[1]):
        target=y[:,j].astype(float)
        def objective(w):
            score=z@w
            loss=np.mean(np.logaddexp(0,score)-target*score)+.5*np.dot(penalty*w,w)/len(z)
            gradient=z.T@(expit(score)-target)/len(z)+penalty*w/len(z)
            return loss,gradient
        initial=np.zeros(z.shape[1]);p=target.mean();initial[0]=np.log(p/(1-p))
        result=minimize(objective,initial,jac=True,method='L-BFGS-B',options={'maxiter':2000,'maxcor':50,'ftol':1e-10,'gtol':1e-6})
        if not result.success:raise RuntimeError('Training optimization did not converge for '+CLASSES[j]+': '+str(result.message))
        weights.append(result.x);diagnostics.append(dict(label=CLASSES[j],success=bool(result.success),
            iterations=int(result.nit),message=str(result.message),objective=float(result.fun)))
    return mean,sd,np.stack(weights,axis=1),diagnostics

def predict(f,model):return expit(np.c_[np.ones(len(f)),(f-model['mean'])/model['scale']]@model['weights'])

def metrics(target,prediction,threshold):
    target=np.asarray(target,int);decision=prediction>=threshold
    tp=(decision&(target==1)).sum(0);fp=(decision&(target==0)).sum(0);fn=(~decision&(target==1)).sum(0)
    f1=2*tp/np.maximum(2*tp+fp+fn,1);auc=[]
    for j in range(target.shape[1]):
        pos=target[:,j]==1;n1=int(pos.sum());n0=len(pos)-n1
        ranks=rankdata(prediction[:,j]);auc.append(float((ranks[pos].sum()-n1*(n1+1)/2)/(n1*n0)) if n1 and n0 else None)
    return dict(samples=len(target),macro_auroc=float(np.mean([v for v in auc if v is not None])),
        macro_f1=float(f1.mean()),micro_f1=float(2*tp.sum()/max(2*tp.sum()+fp.sum()+fn.sum(),1)),
        exact_match=float(np.mean(np.all(decision==target,axis=1))),brier=float(np.mean((prediction-target)**2)),
        per_class={c:dict(auroc=auc[j],f1=float(f1[j]),positives=int(target[:,j].sum()),predicted_positives=int(decision[:,j].sum())) for j,c in enumerate(CLASSES)})

def evaluate(dataset_dir=DATA,candidate_values=None,phase='validation',return_arrays=True):
    dataset_dir=Path(dataset_dir)
    with np.load(dataset_dir/'prepared.npz',allow_pickle=False) as a:
        mask=(a['split']==PHASES[phase])&a['eligible'];target=a['target'][mask]
        if candidate_values is None:values=a['values'][mask]
        elif len(candidate_values)==len(a['split']):values=np.asarray(candidate_values)[mask]
        elif len(candidate_values)==int(mask.sum()):values=np.asarray(candidate_values)
        else:raise ValueError('Candidate must cover complete dataset or eligible phase')
    with np.load(dataset_dir/'model.npz',allow_pickle=False) as f:model={k:f[k] for k in f.files}
    pred=predict(features(values),model)
    result=dict(metrics=metrics(target,pred,model['threshold']),task_constraints=dict(
        finite=bool(np.isfinite(values).all()),shape_preserved=values.shape[1:]==(1000,12),
        units='mV',task='fixed clean-trained 5-superclass multilabel ECG classification',
        clinical_utility_threshold=None))
    if return_arrays:result['prediction']=pred
    return result

def prepare():
    for p in (RAW,DATA,OUT):p.mkdir(parents=True,exist_ok=True)
    archive=RAW/'official-1.0.3.zip'
    if not archive.exists() and not (RAW/'download_complete.json').exists():
        part=archive.with_suffix('.zip.part')
        if not zipfile.is_zipfile(part):raise ValueError('Official archive download must finish first')
        part.rename(archive)
    source_hash=sha(archive) if archive.exists() else None;records=[];file_hashes={};header_patterns=set()
    with (zipfile.ZipFile(archive) if archive.exists() else LocalArchive()) as z:
        base=next(n[:-len('ptbxl_database.csv')] for n in z.namelist() if n.endswith('ptbxl_database.csv'))
        for name in ('ptbxl_database.csv','scp_statements.csv','LICENSE.txt','SHA256SUMS.txt','example_physionet.py'):
            blob=z.read(base+name);(RAW/name).write_bytes(blob);file_hashes[name]=hashlib.sha256(blob).hexdigest()
        rows=list(csv.DictReader(io.StringIO((RAW/'ptbxl_database.csv').read_text())))
        statements=list(csv.DictReader(io.StringIO((RAW/'scp_statements.csv').read_text())))
        mapping={row['']:row['diagnostic_class'] for row in statements if row['diagnostic']=='1.0' and row['diagnostic_class'] in CLASSES}
        assert len(mapping)>20
        official={}
        for line in (RAW/'SHA256SUMS.txt').read_text().splitlines():
            digest,name=line.split(maxsplit=1);official[name.lstrip('*').removeprefix('./')]=digest
        values=np.empty((len(rows),1000,12),np.float32);target=np.zeros((len(rows),5),np.uint8)
        patients=[];folds=[];ids=[];hashes=[]
        for i,row in enumerate(rows):
            fn=row['filename_lr'];blob=z.read(base+fn+'.dat');head=z.read(base+fn+'.hea')
            for suffix,data in (('.dat',blob),('.hea',head)):
                digest=hashlib.sha256(data).hexdigest();expected=official[fn+suffix]
                if digest!=expected:raise ValueError('Official checksum mismatch: '+fn+suffix)
                records.append(dict(path=fn+suffix,sha256=digest,bytes=len(data)))
            values[i],leads,gains,zeros=decode_signal(head.decode(),blob)
            if i==0:field_names=leads
            assert leads==field_names
            header_patterns.add((tuple(gains),tuple(zeros)))
            for code in ast.literal_eval(row['scp_codes']):
                if code in mapping:target[i,CLASSES.index(mapping[code])]=1
            ids.append(int(row['ecg_id']));patients.append(int(float(row['patient_id'])));folds.append(int(row['strat_fold']))
            hashes.append(hashlib.sha256(blob).hexdigest())
            if i%4000==0:print('decoded',i,'/',len(rows),flush=True)
    folds=np.asarray(folds);patients=np.asarray(patients)
    split=np.where(folds<=7,0,np.where(folds==8,1,np.where(folds==9,2,3))).astype(np.uint8)
    eligible=target.any(1)
    patient_sets=[set(patients[split==i].tolist()) for i in range(4)]
    assert all(not patient_sets[i]&patient_sets[j] for i in range(4) for j in range(i))
    # Exact waveform duplicate audit; official v1.0.3 removed known duplicates.
    seen={};cross_duplicates=[]
    for i,h in enumerate(hashes):
        if h in seen and split[i]!=split[seen[h]]:cross_duplicates.append([ids[seen[h]],ids[i]])
        seen[h]=i
    assert not cross_duplicates
    np.savez_compressed(DATA/'prepared.npz',values=values,target=target,split=split,field_names=np.array(field_names),
        row_ids=np.asarray(ids),patient_ids=patients,official_fold=folds,eligible=eligible,label_names=np.array(CLASSES))
    write(RAW/'consumed_file_manifest.json',records)
    f=features(values);train=(split==0)&eligible;dev=(split==1)&eligible
    mean,sd,weights,diagnostics=fit_model(f[train],target[train])
    model=dict(mean=mean,scale=sd,weights=weights);pred=predict(f,model)
    thresholds=[]
    for j in range(5):
        choices=np.arange(.05,.951,.05)
        scores=[]
        for threshold in choices:
            d=pred[dev,j]>=threshold;t=target[dev,j];tp=np.count_nonzero(d&(t==1))
            scores.append(2*tp/max(2*tp+np.count_nonzero(d&(t==0))+np.count_nonzero(~d&(t==1)),1))
        thresholds.append(float(choices[np.argmax(scores)]))
    threshold=np.array(thresholds);prior=target[train].mean(0)
    # Give the constant reference the same development-only threshold rule.
    # Its F1 must not be artificially zero simply because every prevalence<.5.
    prior_threshold=[]
    for j in range(5):
        choices=np.arange(.05,.951,.05);scores=[];t=target[dev,j]
        for cutoff in choices:
            d=np.full(len(t),prior[j]>=cutoff);tp=np.count_nonzero(d&(t==1))
            scores.append(2*tp/max(2*tp+np.count_nonzero(d&(t==0))+np.count_nonzero(~d&(t==1)),1))
        prior_threshold.append(float(choices[np.argmax(scores)]))
    np.savez_compressed(DATA/'model.npz',**model,threshold=threshold,training_prior=prior,prior_threshold=np.array(prior_threshold))
    results={}
    for phase,code in PHASES.items():
        mask=(split==code)&eligible;p=pred[mask];t=target[mask]
        results[phase]=dict(model=metrics(t,p,threshold),constant_prior=metrics(t,np.broadcast_to(prior,p.shape),np.array(prior_threshold)),
            model_at_fixed_0_5=metrics(t,p,.5),records=int((split==code).sum()),patients=len(patient_sets[code]),eligible=int(mask.sum()))
        np.savez_compressed(OUT/(phase+'_predictions.npz'),prediction=p,target=t,row_ids=np.asarray(ids)[mask])
    metadata=dict(dataset_id='D20',name='PTB-XL',version='1.0.3',structure='record,time,lead',
        source=dict(page='https://physionet.org/content/ptb-xl/1.0.3/',download_url=URL if source_hash else S3,archive_sha256=source_hash,
            version_doi='10.13026/kfzx-aw45',paper_doi='10.1038/s41597-020-0495-6',license='CC BY 4.0',metadata_sha256=file_hashes),
        shape=list(values.shape),dtype='float32',units=['mV']*12,sample_period_seconds=.01,sample_interval_seconds=.01,
        original_resolution_mV=.001,conversion='Official WFDB format16 little-endian int16; (digital-baseline)/gain; no signal filtering, resizing or normalization of stored values',
        native_quantum=[.001]*12,lower=[None]*12,upper=[None]*12,integer_columns=[],
        scope='Complete official v1.0.3 metadata-listed records100; diagnostic task excludes records without mapped superclass labels',
        labels=CLASSES,label_rule='Union of diagnostic_class for diagnostic SCP statement keys; likelihood zero means unknown confidence, not an absent label',
        split_rule='Official patient-disjoint folds1-7 training,8 development,9 detection calibration,10 final validation; official fold9 is not used to select parameters',
        split_adaptation='Adds calibration reserve compared with official folds1-8 training; this is not a paper-score reproduction',
        task='Five-superclass multilabel ECG classification',task_kind='multilabel',task_entry='scripts.rp1.prepare_ptbxl_v3:evaluate',
        rcv_mapping=dict(reference='II',target='I',reference_column=1,target_column=0,units='mV',
            selection='Fixed same-unit limb leads before watermark results; temporal groups stay within each ECG recording'),
        model='Per-label L2 logistic regression on336 fixed numeric amplitude/derivative/frequency/lag features; standardized using training only',
        thresholds=thresholds,constant_prior_thresholds=prior_threshold,
        threshold_source='Both logistic and constant-prior references use development fold8 F1 grid0.05..0.95; no calibration/validation selection',
        optimizer=diagnostics,optimizer_protocol=dict(method='L-BFGS-B',maxiter=2000,maxcor=50,ftol=1e-10,gtol=1e-6,
            revision_reason='Initial400-iteration models reached the optimizer iteration cap. Training-objective-only convergence check justified a common larger fixed cap and history; no validation-based parameter selection.',
            initial_artifacts='results/rp1_scientific_expansion_v3/provenance/ptbxl_pre_convergence'),
        protected_fields=['patient_ids','row_ids','official_fold','split','target','label_names'],
        constraints='Finite mV waveform with unchanged record/time/lead shape; no universal clinical error tolerance asserted',
        checks=dict(header_checksums_verified=True,official_SHA256_verified_files=len(records),patient_overlap=0,
            cross_split_exact_waveform_duplicates=0,header_gain_baseline_patterns=len(header_patterns)),
        limitations=['Simple fixed-feature task baseline, not clinical deployment or state of the art.',
            'Classification invariance alone does not establish preservation of diagnostic morphology or clinical suitability.',
            'Only the officially downsampled100Hz recordings are evaluated; not500Hz or other hospitals.'])
    write(DATA/'metadata.json',metadata);write(OUT/'baseline.json',dict(metadata=metadata,results=results))
    checks={}
    # Candidate sensitivity is checked on a genuine phase, preserving labels and model.
    val=(split==3)&eligible;unchanged=evaluate(DATA,values,'validation')
    assert np.allclose(unchanged['prediction'],pred[val],rtol=1e-7,atol=1e-9)
    altered=values[val].copy();altered[:,:,0]=0
    modified=evaluate(DATA,altered,'validation')
    checks=dict(baseline_replay_max_abs=float(abs(unchanged['prediction']-pred[val]).max()),
        first_lead_zeroing_prediction_max_abs=float(abs(modified['prediction']-pred[val]).max()),
        candidate_features_recomputed=bool(np.any(modified['prediction']!=pred[val])),checks=metadata['checks'])
    write(OUT/'verification.json',checks)
    files=[DATA/'prepared.npz',DATA/'metadata.json',DATA/'model.npz',OUT/'baseline.json',OUT/'verification.json',Path(__file__)]
    write(OUT/'manifest.json',{str(p.relative_to(ROOT)):dict(sha256=sha(p),bytes=p.stat().st_size) for p in files})
    report=['# PTB-XL 数值ECG数据预检与固定任务基线','',f'完整读取官方1.0.3的 {len(rows):,} 条100Hz记录，每条1000×12个mV数值。未使用ECG图片或音频水印。',
        '', '来源：[PhysioNet PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)，CC BY 4.0。',
        '', '官方患者隔离fold1–7训练、8开发、9检测校准、10最终验证。官方SCP诊断映射到NORM/MI/STTC/CD/HYP五个多标签；无映射标签记录保留数据但不评分。',
        '', '|划分|评分记录|患者|模型 macro AUROC|模型 macro F1|常量 AUROC|', '|---|---:|---:|---:|---:|---:|']
    for phase,r in results.items():report.append(f'|{phase}|{r["eligible"]}|{r["patients"]}|{r["model"]["macro_auroc"]:.6f}|{r["model"]["macro_f1"]:.6f}|{r["constant_prior"]["macro_auroc"]:.6f}|')
    report+=['','336维固定数值特征＋五个L2 logistic模型；标准化只在训练集拟合，判定阈值只用开发集。所有波形源文件逐一通过官方SHA256、头文件初始值和checksum校验。患者跨划分重叠及波形精确重复均为0。',
        '', 'evaluate接口对候选数值重新计算特征，原始重放与保存预测一致；第一导联置零的敏感性检查改变预测。',
        '', '**限制**：这是实际数值下游任务基线，不是医学诊断系统；分类保持不能自动证明波形细节或临床可用性保持。本批尚未执行水印比较。']
    (OUT/'report.md').write_text('\n'.join(report)+'\n')
    print(json.dumps(dict(shape=list(values.shape),validation=results['validation'],checks=checks),ensure_ascii=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--download',action='store_true');args=parser.parse_args()
    if args.download:download_official()
    prepare()
