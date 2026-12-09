"""Reuse predictions to separate quantization, watermark and sparse-input effects."""
from pathlib import Path
import sys,json,csv
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import numerical_batch_v1 as base
from scripts.rp1 import prepare_numerical_materials_v1 as materials
OUT=ROOT/'results/rp1_numerical_methods_v2_review';RUN=ROOT/'results/rp1_numerical_methods_v2'

def metrics(y,p,classes=None):
    if not len(y):return dict(n=0)
    if classes is None:return dict(n=len(y),rmse=float(np.sqrt(np.mean((p-y)**2))),mae=float(np.mean(abs(p-y))))
    scores=[]
    for k in classes:
        tp=((p==k)&(y==k)).sum();den=(p==k).sum()+(y==k).sum()
        scores.append(2*tp/den if den else 0.)
    return dict(n=len(y),accuracy=float(np.mean(y==p)),macro_f1=float(np.mean(scores)))

def constraints(x,ints,lo,hi,names,did):
    x=x.reshape(-1,len(names))
    r=dict(nonfinite=int((~np.isfinite(x)).sum()),below_lower=int((x<lo).sum()),above_upper=int((x>hi).sum()),
           noninteger=int((x[:,ints]!=np.rint(x[:,ints])).sum()) if ints else 0)
    if did=='D17':r.update(materials.descriptor_checks(x,names))
    return r

def main():
    rows=[]; cache={}
    for p in sorted(RUN.glob('execution/*/*/validation/r*/record.json')):
        r=json.loads(p.read_text())
        if r.get('status')!='validation_complete_including_failures':continue
        did=r['dataset']
        if did not in cache:
            a,m=base.load(did); names=a['field_names'].astype(str).tolist();ints,lo,hi=base.constraints(m,names)
            with np.load(RUN/'baselines'/did/'validation'/'controls.npz',allow_pickle=False) as f:control=dict(f)
            evalmask=(a['split']==3)&a.get('eligible',np.ones(len(a['split']),bool));evalrows=np.flatnonzero(evalmask)
            classes=np.unique(a['target'][a['split']==0]) if did in ('D11','D12','D14','D15') else None
            cache[did]=(a,names,ints,lo,hi,control,evalmask,evalrows,classes)
        a,names,ints,lo,hi,c,evalmask,evalrows,classes=cache[did]
        with np.load(p.parent/'candidate.npz',allow_pickle=False) as f:idx=f['indices'];wm=f['values']
        with np.load(p.parent/'prediction.npz',allow_pickle=False) as f:pred=f['prediction']
        original=a['values'][idx];represented=c['represented'];rawpred=c['clean_prediction'];reppred=c['represented_prediction']
        assert len(pred)==len(evalrows)==len(rawpred)==len(reppred)
        supported=np.zeros(len(a['values']),bool);supported[idx]=True
        changed=np.zeros_like(supported);changed[idx]=np.any(wm!=represented,axis=tuple(range(1,wm.ndim)))
        if did=='D16':
            def spread(b):return np.array([b[max(0,i-5):i+1].any() for i in range(len(b))])
            supported=spread(supported);changed=spread(changed)
        observed=supported[evalmask];actual=changed[evalmask];y=a['target'][evalmask]
        groups={}
        for label,mask in [('full_phase',np.ones(len(y),bool)),('common_support_exposed',observed),('actually_watermark_changed_input',actual)]:
            groups[label]=dict(raw=metrics(y[mask],rawpred[mask],classes),represented=metrics(y[mask],reppred[mask],classes),watermarked=metrics(y[mask],pred[mask],classes),
               prediction_changes_from_raw=int(np.count_nonzero(pred[mask]!=rawpred[mask])),prediction_changes_from_represented=int(np.count_nonzero(pred[mask]!=reppred[mask])),
               prediction_rmse_from_represented=float(np.sqrt(np.mean((pred[mask].astype(float)-reppred[mask].astype(float))**2))) if mask.any() and classes is None else None)
        bounds={k:constraints(v,ints,lo,hi,names,did) for k,v in [('raw',original),('represented',represented),('watermarked',wm)]}
        row=dict(dataset=did,method=r['method'],repeat=r['repeat'],record=str(p.relative_to(ROOT)),full_task_samples=len(y),support_exposed_samples=int(observed.sum()),watermark_changed_input_samples=int(actual.sum()),
            support_exposed_fraction=float(observed.mean()),watermark_changed_input_fraction=float(actual.mean()),metrics=groups,field_and_descriptor_violations_on_support=bounds,
            unchanged_prediction_scope='Only this fixed model and common sparse support; no all-input or scientific usability guarantee',
            classification_macro_policy='fixed training class set; absent classes contribute zero; tiny supported subsets are descriptive' if classes is not None else None)
        rows.append(row)
    base.write(OUT/'exposure.json',rows)
    fields=['dataset','method','repeat','full_task_samples','support_exposed_samples','watermark_changed_input_samples','support_exposed_fraction','watermark_changed_input_fraction','full_prediction_changes_vs_rep','exposed_prediction_changes_vs_rep','raw_constraint_count','represented_constraint_count','watermarked_constraint_count','represented_std_above_range','watermarked_std_above_range','full_task_delta_vs_rep','exposed_task_delta_vs_rep']
    with (OUT/'exposure.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:
            flat={k:r[k] for k in fields if k in r}
            for label,col in [('full_phase','full'),('common_support_exposed','exposed')]:
                g=r['metrics'][label];flat[col+'_prediction_changes_vs_rep']=g['prediction_changes_from_represented']
                key='accuracy' if 'accuracy' in g['raw'] else 'rmse'
                flat[col+'_task_delta_vs_rep']=g['watermarked'].get(key,0)-g['represented'].get(key,0)
            for label in ('raw','represented','watermarked'):
                b=r['field_and_descriptor_violations_on_support'][label];flat[label+'_constraint_count']=sum(b[k] for k in ('nonfinite','below_lower','above_upper','noninteger'))
                if label!='raw':flat[label+'_std_above_range']=b.get('std_above_range',0)
            w.writerow(flat)
    lines=['# 数值批量比较：独立审查与支持子集分析','',
        '本报告复用已保存预测，不重新嵌入。原始数据、共同定点表示、嵌入后数据分别记为 raw、represented、watermarked。共同表示仅作用于预先选定支持，其他输入仍为原始值。', '',
        '检测完整性审查见 review.json：所有已完成验证记录核对成品与校准引用哈希，并从已保存负例重算阈值及检测判定；实际重新调用检测器仅覆盖每种有验证结果的方法一个代表记录（正例、同表示无水印和两个错误密钥），不得表述为全量重新检测。任务重新运行按数据集选代表；本表的支持子集分析覆盖全部已完成验证记录。','',
        '## 实际任务暴露范围','',
        '| 数据 | 完成验证记录 | 全量评分样本 | 共同支持暴露样本 | 暴露比例 |','|---|---:|---:|---:|---:|']
    for did in sorted(cache):
        ds=[r for r in rows if r['dataset']==did];v=ds[0]
        lines.append(f'| {did} | {len(ds)} | {v["full_task_samples"]} | {v["support_exposed_samples"]} | {v["support_exposed_fraction"]:.3%} |')
    lines+=['','D14 支持只有 10 个窗口，统计仅是稀疏修改条件下的描述。D16 的共同暴露包含修改时刻及随后五个预测起点；实际被水印修改输入的样本另计。受支持子集并不是新的独立数据集。分类 macro-F1 固定采用训练类别集合，子集缺失类别按零计，因此小子集绝对数值不适合推广。','',
            '## 变化和约束','', '| 数据 | 水印使预测改变的验证记录 | 水印后字段约束失败记录 | 水印后描述量关系失败记录 |','|---|---:|---:|---:|']
    for did in sorted(cache):
        ds=[r for r in rows if r['dataset']==did]
        altered=sum(r['metrics']['common_support_exposed']['prediction_changes_from_represented']>0 for r in ds)
        failed=sum(any(r['field_and_descriptor_violations_on_support']['watermarked'][k] for k in ('nonfinite','below_lower','above_upper','noninteger')) for r in ds)
        domain=sum(r['field_and_descriptor_violations_on_support']['watermarked'].get('std_above_range',0)>0 for r in ds)
        lines.append(f'| {did} | {altered} | {failed} | {domain} |')
    lines+=['','exposure.csv 提供每条记录的全量/暴露任务变化、预测变化以及三个状态的约束计数；exposure.json 保存全量、共同暴露、实际修改输入三个分组的 accuracy、macro-F1 或 RMSE、MAE。回归误差正变化表示变差，accuracy 正变化表示改善；都不自动构成科学适用性判断。', '',
            '表示控制和水印成品的原生字段约束分别统计，约束失败保留。D17 另核查 std≤range 必要关系；这不是化学可实现性的充分证明。预算和原生整数投影后的失败不进行追加调参。', '',
            '## 审查边界','',
            '- 独立单元测试覆盖整数预算、常量冻结、表示回读、序列实体与时间间隔、RCV温度配对、阈值负例隔离和错误密钥族计数，共 11 项通过。',
            '- 首次运行中集合类型元数据无法写入 JSON；已归档旧代码和协议，修复仅增加确定性序列化与明确的旧摘要续跑兼容。独立差异核对确认没有改动计算参数、支持、数据或算法。原有完成记录未重写。',
            '- 仅是固定模型推理、共同稀疏支持和固定精度/预算条件；未测试重训练、攻击或全数据都被嵌入条件。三次密钥重复不代表三套独立数据。',
            '- 检测错误接受率是固定成品条件下的错误密钥验证，没有全数据分布 FPR 或跨方法同时置信保证。','']
    (OUT/'report.md').write_text('\n'.join(lines))
    print(json.dumps(dict(records=len(rows),datasets=sorted(cache)),ensure_ascii=False))

if __name__=='__main__':main()
