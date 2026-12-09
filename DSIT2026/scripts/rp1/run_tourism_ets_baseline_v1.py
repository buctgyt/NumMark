"""One fixed ETS baseline batch; independent Python scoring; no retry or watermark."""
from pathlib import Path
import argparse,csv,datetime,hashlib,json,os,subprocess,time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
CP=ROOT/'configs/rp1/tourism_ets_baseline_v1.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
c=json.loads(CP.read_text());out=ROOT/c['output'];out.mkdir(exist_ok=True)
parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','run','report']);mode=parser.parse_args().mode
data=ROOT/c['data'];assert sha(data)==c['data_sha256']
rows=[line.split(':') for line in data.read_text(encoding='cp1252').splitlines() if line.startswith('T') and ':' in line]
series=[np.array(r[2].split(','),float) for r in rows]
assert len(series)==366 and all(np.isfinite(v).all() for v in series)
truth=np.stack([v[-24:] for v in series]);seasonal=np.stack([np.tile(v[:-24][-12:],2) for v in series])
old=ROOT/'reports/rp1_tourism_baseline_20261115_v1/observed/scores_and_predictions.npz'
prior=np.load(old);assert np.array_equal(truth,prior['targets']) and np.array_equal(seasonal,prior['seasonal12_predictions'])
env=dict(os.environ,R_LIBS_USER=str(ROOT/c['isolated_library']),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',TZ='UTC')
env['PATH']=str(ROOT/'.env-rp1-k2-author/bin')+os.pathsep+env['PATH']
worker=ROOT/'scripts/rp1/tourism_ets_worker_v1.R'
if mode=='prepare':
    assert not (out/'started.json').exists()
    subprocess.run([str(ROOT/c['rscript']),'--vanilla','-e','stopifnot(as.character(packageVersion("forecast"))=="8.12");library(forecast);library(jsonlite);cat("ENV_OK\\n")'],env=env,check=True)
    inputs=[dict(id=r[0],start=[int(r[1][:4]),int(r[1][5:7])],n_train=len(v)-24,values=v[:-24].tolist()) for r,v in zip(rows,series)]
    dump(out/'training_inputs.json',inputs)
    np.savez(out/'evaluation_reference.npz',targets=truth,seasonal12=seasonal)
    sources=[CP,Path(__file__),worker,data,old,out/'training_inputs.json',out/'evaluation_reference.npz',ROOT/c['source_root']/'models/local_univariate_models.R']
    sources += [p for p in (ROOT/c['isolated_library']).rglob('*') if p.is_file()]
    hashes={str(p.relative_to(ROOT)):sha(p) for p in sources}
    dump(out/'run_manifest.json',{'files':hashes,'automatic_retry':False,'single_fit_per_series':True})
    dump(out/'validation.json',{'status':'PASS','series':366,'test_points':8784,'training_lengths':[min(len(v)-24 for v in series),max(len(v)-24 for v in series)],'same_targets_and_reference_as_deepar':True,'real_fits':0})
    print('PREPARED');raise SystemExit
if mode=='run':
    manifest=json.loads((out/'run_manifest.json').read_text())
    for name,h in manifest['files'].items():assert sha(ROOT/name)==h,name
    with (out/'started.json').open('x') as f:json.dump({'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pid':os.getpid()},f)
    start=time.monotonic()
    with (out/'run.log').open('w') as log:
        proc=subprocess.Popen([str(ROOT/c['rscript']),'--vanilla',str(worker),str(ROOT),str(out)],env=env,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
        while proc.poll() is None:
            dump(out/'heartbeat.json',{'pid':proc.pid,'alive':True,'elapsed_seconds':time.monotonic()-start})
            if time.monotonic()-start>c['timeout_seconds']:
                proc.terminate();proc.wait(timeout=20);break
            time.sleep(2)
    dump(out/'exit.json',{'code':proc.returncode,'elapsed_seconds':time.monotonic()-start})
    dump(out/'heartbeat.json',{'pid':proc.pid,'alive':False,'code':proc.returncode})
    if proc.returncode:raise SystemExit('Worker failed; no automatic retry')
results=[json.loads((out/'series'/r[0]/'result.json').read_text()) for r in rows]
invalid=[r['id'] for r in results if not r['valid']];fallback=[r['id'] for r in results if r['fallback']]
if invalid:
    dump(out/'summary.json',{'status':'INCOMPLETE','invalid':invalid,'fallback':fallback});raise SystemExit('Invalid output; inspect saved conditions')
pred=np.array([r['forecast'] for r in results]);assert pred.shape==truth.shape
rmse=np.sqrt(np.mean((pred-truth)**2,axis=1)); sr=np.sqrt(np.mean((seasonal-truth)**2,axis=1))
den=np.array([np.mean(np.abs(v[:-24][12:]-v[:-24][:-12])) for v in series]);assert (den>0).all()
mase=np.mean(abs(pred-truth),axis=1)/den
summary={'status':'COMPLETED','mean_rmse':float(rmse.mean()),'paper_rmse':c['paper_rmse'],
 'paper_difference_percent':float((rmse.mean()/c['paper_rmse']-1)*100),'paper_match_2dp':round(float(rmse.mean()),2)==c['paper_rmse'],
 'seasonal_rmse':float(sr.mean()),'improvement_vs_seasonal_percent':float((1-rmse.mean()/sr.mean())*100),
 'mean_mase':float(mase.mean()),'better_than_seasonal_series':int((rmse<sr).sum()),'fallback':fallback,'invalid':invalid,
 'baseline_gate_pass':not fallback and float(rmse.mean())<float(sr.mean()),'series':366,'horizon':24,
 'T14':{'ets_rmse':float(rmse[13]),'seasonal_rmse':float(sr[13]),'deepar_rmse':float(prior['rmse'][13])},
 'new_series_fit_calls':366,'watermark_experiments':0,'previous_deepar_status':'supplementary; preserved',
 'scope':'original ETS baseline only; watermark input/training protocols not yet implemented'}
np.savez(out/'scores_and_predictions.npz',targets=truth,predictions=pred,rmse=rmse,mase=mase,seasonal12=seasonal,seasonal12_rmse=sr)
with (out/'逐序列结果.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['id','n_train','model','rmse','seasonal_rmse','deepar_rmse','mase','fallback','seconds'])
    for i,r in enumerate(results):w.writerow([r['id'],r['n_train'],r.get('model'),rmse[i],sr[i],prior['rmse'][i],mase[i],r['fallback'],r['seconds']])
# Independent R arithmetic check using stored forecasts only: no model call.
np.savetxt(out/'predictions.csv',pred,delimiter=',');np.savetxt(out/'targets.csv',truth,delimiter=',')
r_code='a<-as.matrix(read.csv(commandArgs(TRUE)[1],header=FALSE));b<-as.matrix(read.csv(commandArgs(TRUE)[2],header=FALSE));write.table(sqrt(rowMeans((a-b)^2)),commandArgs(TRUE)[3],row.names=FALSE,col.names=FALSE)'
subprocess.run([str(ROOT/c['rscript']),'--vanilla','-e',r_code,str(out/'predictions.csv'),str(out/'targets.csv'),str(out/'R_rmse.txt')],env=env,check=True)
assert np.allclose(rmse,np.loadtxt(out/'R_rmse.txt'),rtol=1e-12,atol=1e-10)
manifest=json.loads((out/'run_manifest.json').read_text())
assert all(sha(ROOT/name)==h for name,h in manifest['files'].items())
dump(out/'summary.json',summary)
dump(out/'verification.json',{'status':'PASS','frozen_inputs_unchanged':True,'R_python_rmse_agreement':True,'model_files':len(list((out/'series').glob('*/model.rds'))),'test_points':8784,'new_verification_fits':0})
decision='通过原始能力检查' if summary['baseline_gate_pass'] else '未通过原始能力检查'
paper='与论文保留两位小数的结果一致' if summary['paper_match_2dp'] else f"较论文差异{summary['paper_difference_percent']:.4f}%"
html=f'''<!doctype html><meta charset="utf-8"><title>Tourism ETS原始基线</title><style>body{{max-width:1050px;margin:36px auto;font-family:Arial,'Microsoft YaHei';line-height:1.7}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ddd;padding:10px;text-align:left}}</style>
<h1>Tourism＋ETS原始基线验证</h1><p><b>{decision}。</b>平均RMSE为{rmse.mean():.4f}，{paper}；季节性参照为{sr.mean():.4f}。本轮没有水印实验。旧Tourism＋DeepAR保留为补充结果。</p>
<table><tr><th>模型／来源</th><th>平均RMSE</th></tr><tr><td>本次ETS</td><td>{rmse.mean():.4f}</td></tr><tr><td>论文ETS</td><td>2542.96</td></tr><tr><td>季节性参照</td><td>{sr.mean():.4f}</td></tr><tr><td>原DeepAR（补充）</td><td>{prior['rmse'].mean():.4f}</td></tr></table>
<p>366条月度序列；每条最后24个月测试，其余训练；训练长度67—309个月。直接调用固定作者源码get_ets_forecasts及forecast 8.12，训练期自动选ETS结构，每序列一次调用，不根据测试结果调参。各序列的内部候选搜索属于原生ETS算法。保存全部模型、参数和状态。</p>
<p>退回季节性预测：{len(fallback)}条；无效预测：{len(invalid)}条。逐序列RMSE与R独立复算一致，数据、源码和旧DeepAR结果哈希未变。R版本和依赖见R_session.txt；使用作者forecast版本不等于全部历史依赖逐项一致。</p>
<p>T14：ETS RMSE={rmse[13]:.2f}，季节性参照={sr[13]:.2f}，旧DeepAR={prior['rmse'][13]:.2f}。ETS结果不能反推旧DeepAR训练偏差的原因。</p>
<p>此处通过表示优于指定简单参照且输出有效，不表示满足领域业务误差阈值。模型输入用途需要固定参数并明确状态更新；训练用途需明确哪些历史观测参与参数估计，不能直接套用DeepAR输入与监督目标分离的实现。下一轮先规定这两种用途，再接入水印。</p>
<p><a href="逐序列结果.csv">逐序列结果</a> · <a href="summary.json">结果摘要</a> · <a href="verification.json">独立核验</a> · <a href="R_session.txt">运行环境</a></p>'''
(out/'Tourism_ETS原始基线验证.html').write_text(html)
print(json.dumps(summary,ensure_ascii=False,indent=2))
