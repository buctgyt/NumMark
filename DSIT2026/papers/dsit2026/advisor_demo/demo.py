"""DSIT现场核验。只读实验目录，所有模型均来自本项目的已保存产物。"""
import csv, hashlib, json, sys, os
from pathlib import Path
from fractions import Fraction
import numpy as np
import joblib
from sklearn.metrics import f1_score
HERE=Path(__file__).resolve().parent
P=HERE.parent
R=P.parents[1]
E=P/'evidence'
S=R/'scripts/rp1'
REPORT=R/'reports'
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def check(condition, message):
    if not condition: raise ValueError(message)
def near(x,y): np.testing.assert_allclose(x,y,rtol=2e-6,atol=1e-9)
sys.path.insert(0,str(S))
def save_csv(name,header,rows):
    directory=os.environ.get('NUMMARK_DEMO_OUTPUT')
    if directory:
        path=Path(directory)/name
        with path.open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f);writer.writerow(header);writer.writerows(rows)

def classification(d):
    import k1_qim_grouped_v2 as qim
    c=read(R/'configs/rp1/k1_qim_grouped_v2.json')
    base=R/c['original_results']/d
    cond=R/c['output']/d/'QIM-grouped64-v2/a0.01/S1/watermarked'
    frozen=R/c['output']/'frozen/scripts/rp1'
    for name in ['k1_qim_grouped_v2.py','k1_watermark_adapter.py']:
        check(sha(S/name)==sha(frozen/name),name)
    prep=read(base/'data/preparation.json')
    check(sha(R/prep['source'])==prep['source_sha256'],'原始数据包指纹不匹配')
    t=np.load(base/'data/test.npz'); x=t['x']; ids=t['row_id']; y=t['y']
    if d=='htru2':
        import zipfile
        with zipfile.ZipFile(R/prep['source']) as z:
            raw=np.asarray(list(csv.reader(z.read('HTRU_2.csv').decode().splitlines())),dtype=float)
        selected=[r['row_id'] for r in csv.DictReader((base/'data/split_manifest.csv').open()) if r['split']=='test']
        np.testing.assert_array_equal(selected,ids)
        evaluation=raw[np.asarray(selected,dtype=int)-1]
        np.testing.assert_array_equal(evaluation[:,:-1],x)
        np.testing.assert_array_equal(evaluation[:,-1],y)
        print('HTRU2 原始记录 → 固定测试集，逐行核对了特征、标签和记录 ID')
    sd=np.load(base/'data/train.npz')['x'].std(axis=0)
    cols=c['datasets'][d]['mutable_indices']; w=np.loadtxt(cond/'carrier.csv',delimiter=',',skiprows=1,ndmin=2)
    ck=read(cond/'input_checks.json')
    check(sha(cond/'carrier.csv')==ck['csv_sha256'] and np.array_equal(ids,np.load(cond/'row_ids.npy')),'载体或记录顺序不匹配')
    names=read(R/c['datasets'][d]['config'])['data']['features']
    check(next(csv.reader((cond/'carrier.csv').read_text().splitlines()))==names,'列序不匹配')
    key=hashlib.sha256(b'K1-utility-20261114/key').digest()
    bits=qim.qim_extract(w[:,cols],[f'{d}/{i}' for i in ids],[names[i] for i in cols],key,.01*sd[cols],f'{d}/S1')
    truth=np.unpackbits(np.frombuffer(hashlib.sha256(b'K1-utility-20261114/message').digest()[:8],np.uint8))
    check(len(bits)==len(truth)==64,'信息位数不同')
    errors=int(np.count_nonzero(np.asarray(bits)!=truth)); delta=w-x
    check(errors==0 and ck['status']=='valid' and np.isfinite(w).all() and (abs(delta)<=.01*sd+1e-12).all() and (delta[:,[i for i in range(x.shape[1]) if i not in cols]]==0).all(),'无攻击准入检查未通过')
    nrmse=np.sqrt(np.mean((delta[:,sd>0]/sd[sd>0])**2))
    print(f'\n{d} / QIM / S1 / α=0.01   原始包 {prep["source"]}\n评价集 {x.shape}，修改 {np.count_nonzero(delta)}/{x.size} 单元，无攻击 BER={errors}/64，NRMSE={nrmse:.9f}')
    if d=='htru2':
        paper=next(r for r in read(E/'htru2_joint.json') if r['name']=='QIM')
        near(nrmse,paper['nrmse'])
    save_csv(d+'_watermark_checks.csv',['记录数','总单元数','修改单元数','信息位数','错误位数','BER','NRMSE'],[[len(x),x.size,np.count_nonzero(delta),len(bits),errors,errors/len(bits),nrmse]])
    scores=[]
    for model in ['LR','HGB','SVM']:
        result=read(cond/model/'result.json')
        path=base/'candidates'/result['selected_original_candidate']/'model.joblib'
        check(sha(path)==result['model_sha256'],'模型指纹不匹配')
        clf=joblib.load(path); before=clf.predict(x); after=clf.predict(w)
        pairs=list(csv.DictReader((cond/model/'paired_predictions.csv').open()))
        check([r['row_id'] for r in pairs]==list(map(str,ids)),'预测 ID 不匹配')
        for col,arr in [('true_code',y),('original_prediction',before),('candidate_prediction',after)]:
            np.testing.assert_array_equal([int(r[col]) for r in pairs],arr)
        f0,f1=[f1_score(y,a,average='macro') for a in [before,after]]
        changed=int((before!=after).sum()); loss=100*(f0-f1)
        near(loss,result['macro_f1_drop_pp'])
        if d=='htru2':
            ref=next(r for r in paper['utility'] if r['family']==model)
            near(loss,ref['macro_f1_drop_pp']);check(changed==ref['prediction_changed_count'],'Table III 不一致')
        scores.append([model,f0,f1,loss,changed,len(y)])
        save_csv(f'{d}_{model}_predictions.csv',['记录ID','真实标签编码','原始预测编码','水印预测编码','是否改判'],zip(ids,y,before,after,before!=after))
        print(f'{model:3}  原始宏F1 {f0:.6f}  水印宏F1 {f1:.6f}  下降 {loss:+.4f} 个百分点  改判 {changed} 条')
    save_csv(d+'_classification_scores.csv',['模型','原始宏F1','水印宏F1','宏F1下降_百分点','改判数','记录数'],scores)

def protection():
    folder=E/'mber_20261118'; rows=read(folder/'conditions.json')
    grid=read(folder/'htru2_mber_v1.json')['attack_grids'];profiles=read(folder/'plot_audit.json')['rows'];n=0
    scores=[]
    for p in profiles:
        means=[]
        for a,levels in grid.items():
            rs=[r for r in rows if r['method']==p['method'] and r['attack']==a]
            check(sorted(r['level'] for r in rs)==sorted(levels),'攻击条件不一致')
            fractions=[Fraction(r['errors'],r['information_bits']) for r in rs]
            for v,r in zip(fractions,rs):near(float(v),r['ber'])
            means.append(sum(fractions)/len(rs));n+=len(rs)
        val=sum(means)/len(means);check(val==Fraction(p['exact_mBER']),p['name'])
        scores.append([p['name'],*map(float,means),float(val)])
        print(f'{p["name"]:18} mBER {float(val):.6f}')
    save_csv('robustness_scores.csv',['适配',*grid,'mBER'],scores)
    check(n==528,'攻击数不符');print('Figure 2 核对 528 个已执行攻击条件')
def reconstruct(reference):
    import k3_reconstruction_v1 as k3
    p=k3.OUT;m=k3.model()
    coef=k3.coefficients(np.load(p/'conditions/QIM-sst-reconstruction-s1-v1/a0.01/observations.npy'),m)
    score=k3.score(coef,m,np.load(p/'inputs/evaluation.npy',mmap_mode='r'),np.load(p/'baseline/reconstructed.npy',mmap_mode='r'))
    near(score['output_rmse_C'],reference)
    save_csv('sst_reconstruction_scores.csv',['周数','未观测格点数','重建RMSE_C','输出RMSE_C'],[[score['weeks'],score['unobserved_cells'],score['rmse_C'],score['output_rmse_C']]])
    save_csv('weekly_reconstruction_scores.csv',['评价周序号','重建RMSE_C','输出RMSE_C'],zip(range(1,score['weeks']+1),score['per_week_rmse_C'],score['per_week_output_rmse_C']))
    print(f'SST / QIM / S1  实算 {score["weeks"]} 周 POD 重建，未观测格点 {score["unobserved_cells"]} 个，输出 RMSE {score["output_rmse_C"]:.6f} °C')

def uses():
    matrix={r['method']:r for r in read(E/'tourism_ets_20261119/fixed_alpha_matrix.json')}
    forecasts=[]
    def compare(dataset,stage,base,wm,y,ref):
        check(base.shape==wm.shape==y.shape,'预测形状不符')
        err=lambda a,b:np.sqrt(np.mean((a-b)**2,axis=1)).mean()
        rel=100*(float(err(wm,y))/float(err(base,y))-1); out=float(err(base,wm))
        near(rel,ref['relative']);near(out,ref['output_rmse'])
        forecasts.append([dataset,stage,*y.shape,err(base,y),err(wm,y),rel,out])
        print(f'   预测矩阵 {y.shape}  相对 RMSE {rel:+.4f}%  输出 RMSE {out:.5f}')
    t=np.load(E/'tourism_ets_20261119/baseline_predictions.npz')
    for r in read(E/'tourism_ets_20261119/results.json'):
        if r['method']=='Li-T':
            print('Tourism ETS / Li-T /',r['stage'])
            compare('Tourism',r['stage'],t['predictions'],np.load(R/r['carrier']['prediction_file']),t['targets'],matrix['Li-T']['tourism_'+r['stage']])
    el=REPORT/'rp1_k2_watermark_s1_20261115_v2_gpu'
    print('Electricity DeepAR / QIM / S1')
    compare('Electricity','S1',np.load(el/'clean_control/predictions.npy'),np.load(el/'conditions/QIM-electricity-s1-v2/a0.01/prediction/predictions.npy'),np.load(R/'data/rp1_k2_electricity_v1/targets.npy'),matrix['QIM']['electricity_S1'])
    save_csv('forecast_scores.csv',['数据集','场景','序列数','预测步数','原始RMSE','水印RMSE','相对RMSE变化_%','输出RMSE'],forecasts)
    reconstruct(matrix['QIM']['sst']['output_rmse'])
    p=REPORT/'rp1_k4_mhw_20261115_v1';reg='NE_Pacific'
    mask=np.load(p/'inputs'/reg/'arrays.npz')['score']
    a=np.load(p/'baseline'/reg/'arrays.npz')['membership'][mask]
    b=np.load(p/'conditions'/reg/'QIM-mhw-domain-v1/a0.01/utility/arrays.npz')['membership'][mask]
    pct=100*(a!=b).mean();near(pct,matrix['QIM']['mhw']['regions'][reg])
    save_csv('regional_heatwave_scores.csv',['区域','改变格点日','评分格点日','改变比例_%'],[[reg,np.count_nonzero(a!=b),a.size,pct]])
    print(f'海洋热浪 / QIM / S3  东北太平洋成员改变 {(a!=b).sum()}/{a.size} 格点日 ({pct:.4f}%)')
if __name__=='__main__':
    part=sys.argv[1] if len(sys.argv)>1 else 'all'
    if part in ('all','class'): 
        for d in ['htru2','dry_bean']:classification(d)
    if part in ('all','attack'):protection()
    if part in ('all','uses'):uses()
    check(part in ['all','class','attack','uses'],'未知项目')
    print('PASS  本次计算与对应的已保存结果一致')
