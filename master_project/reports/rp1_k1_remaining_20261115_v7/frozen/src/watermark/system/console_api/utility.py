"""Clean-trained fixed regression; persist a safe JSON model and paired predictions."""
import csv
import io
import json
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from .codec import parse_csv
from .storage import InputError, Store, canonical, sha
from .execution import results_for_plan
from . import robustness

SEED = 20261114
PROTOCOL = 'clean-trained-fixed-regression-v1'


def sources():
    root=Path(__file__).parent
    return {n:sha((root/n).read_bytes()) for n in ('utility.py','utility_schemas.py','utility_storage.py')}


def matrix(raw, features, target):
    headers, physical, indices = parse_csv(raw)
    try:
        x=np.array([[float(physical[i][headers.index(f)]) for f in features] for i in indices],dtype=np.float64)
        y=np.array([float(physical[i][headers.index(target)]) for i in indices],dtype=np.float64)
    except (ValueError,OverflowError) as e:raise InputError('任务输入与目标必须是完整数值，不自动填补或转换') from e
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.max(np.abs(x))>1e12 or np.max(np.abs(y))>1e12:
        raise InputError('任务数值须有限且绝对值不超过 1e12')
    return x,y


def split_rows(raw, spec):
    headers,rows,ix=parse_csv(raw);n=len(ix)
    if n<40:raise InputError('固定回归任务至少需要 40 条记录')
    order=np.arange(n)
    if spec['split']=='time_order':
        try:
            col=headers.index(spec['time_column'])
            stamps=[datetime.fromisoformat(rows[i][col].strip()) for i in ix]
            order=np.array(sorted(range(n),key=lambda i:stamps[i]))
        except (ValueError,TypeError) as e:raise InputError('时间列须为时区一致的 ISO 日期时间') from e
    cut=int(n*spec['train_fraction'])
    if spec['split']=='time_order':
        # A timestamp group cannot straddle training and evaluation.
        while cut<n and stamps[order[cut]]==stamps[order[cut-1]]:cut+=1
    if cut<20 or n-cut<10:raise InputError('划分后训练集至少 20 行，评价集至少 10 行；相同时间不跨集合')
    return order[:cut],order[cut:]


def prepare_task(store, us, spec):
    plan=store.plan(spec.plan_id);u=plan['spec']['utility'];fields={f['name']:f for f in plan['spec']['fields']}
    if u['downstream_task']!='regression':raise InputError('当前在线任务执行仅接入回归，请在需求页设置回归任务')
    if not u['target_column'] or not u['feature_columns'] or len(u['feature_columns'])>64:
        raise InputError('回归须指定目标和 1–64 个特征列')
    if u['target_column'] in u['feature_columns']:raise InputError('目标列不能作为特征')
    target=fields[u['target_column']]
    if target['role']!='target' or target['permission']!='protect':raise InputError('任务目标列须禁止修改并标为目标')
    if spec.time_column:
        t=fields.get(spec.time_column)
        if not t or t['role']!='time' or t['permission']!='protect':raise InputError('时间划分列须标为时间并禁止修改')
        if spec.time_column in u['feature_columns']:raise InputError('时间列不直接作为数值特征；本接口不自动编码时间')
    raw=store.raw_dataset(plan['dataset']['id'])
    if sha(raw)!=plan['dataset']['sha256']:raise InputError('原始数据版本不一致',409)
    matrix(raw,u['feature_columns'],u['target_column']);split_rows(raw,spec.model_dump())
    condition=dict(protocol=PROTOCOL,dataset=plan['dataset'],features=u['feature_columns'],target=u['target_column'],
        model=spec.model,split=spec.split,time_column=spec.time_column,train_fraction=spec.train_fraction,
        seed=SEED,sources=sources(),numpy=np.__version__,sklearn=sklearn.__version__,
        parameters={'alpha':1.0} if spec.model=='ridge' else dict(n_estimators=100,max_depth=12,min_samples_leaf=3,n_jobs=1),
        scope='模型仅在原始训练集拟合；同一评价集比较原始与水印输入；不评价水印训练用途')
    return us.reserve('task',condition,plan['id'])


def predict(model,x):
    if model['kind']=='ridge':
        return ((x-np.array(model['mean']))/np.array(model['scale']))@np.array(model['coef'])+model['intercept']
    # sklearn tree inference casts features to float32. Preserve that convention.
    x=x.astype(np.float32);out=np.zeros(len(x))
    for tree in model['trees']:
        left=np.array(tree['left']);right=np.array(tree['right']);feature=np.array(tree['feature']);threshold=np.array(tree['threshold']);value=np.array(tree['value'])
        nodes=np.zeros(len(x),dtype=int)
        for _ in range(14):
            active=np.flatnonzero(left[nodes]!=-1)
            if not len(active):break
            at=nodes[active]
            nodes[active]=np.where(x[active,feature[at]]<=threshold[at],left[at],right[at])
        out+=value[nodes]
    return out/len(model['trees'])


def metrics(y,p):
    if not np.isfinite(p).all():raise InputError('模型产生非有限预测值')
    mse=float(np.mean((p-y)**2));den=float(np.sum((y-y.mean())**2))
    return dict(mae=float(np.mean(np.abs(p-y))),rmse=float(np.sqrt(mse)),r2=1-float(np.sum((p-y)**2))/den if den>0 else None)


def train(store,us,identity):
    r=us.run(identity)
    if r['status']!='running':return
    start=time.perf_counter()
    try:
        c=r['condition']
        if c['sources']!=sources():raise InputError('用途执行代码已变化，任务停止')
        raw=store.raw_dataset(c['dataset']['id'])
        if sha(raw)!=c['dataset']['sha256']:raise InputError('训练数据版本不一致')
        x,y=matrix(raw,c['features'],c['target']);tr,te=split_rows(raw,c)
        with threadpool_limits(limits=1):
            if c['model']=='ridge':
                mean=x[tr].mean(axis=0);scale=x[tr].std(axis=0);scale[scale==0]=1
                fitted=Ridge(alpha=1,solver='svd').fit((x[tr]-mean)/scale,y[tr])
                model=dict(kind='ridge',mean=mean.tolist(),scale=scale.tolist(),coef=fitted.coef_.tolist(),intercept=float(fitted.intercept_))
                expected=fitted.predict((x[te]-mean)/scale)
            else:
                fitted=ExtraTreesRegressor(**c['parameters'],random_state=c['seed']).fit(x[tr],y[tr])
                model=dict(kind='extra_trees',trees=[dict(left=t.tree_.children_left.tolist(),right=t.tree_.children_right.tolist(),feature=t.tree_.feature.tolist(),threshold=t.tree_.threshold.tolist(),value=t.tree_.value[:,0,0].tolist()) for t in fitted.estimators_])
                expected=fitted.predict(x[te])
        model.update(features=c['features'],target=c['target'],training_rows=tr.tolist(),evaluation_rows=te.tolist())
        arts=[us.save_artifact(identity,'model.json',canonical(model).encode())]
        model=json.loads(us.artifact(identity,'model.json'));pred=predict(model,x[te])
        if not np.allclose(expected,pred,rtol=1e-12,atol=1e-10):raise InputError('保存回读后的模型预测与训练模型不一致')
        base=metrics(y[te],pred);constant=metrics(y[te],np.full(len(te),y[tr].mean()))
        us.update(identity,status='completed',phase='completed',artifacts=arts,metrics=dict(original=base,constant_baseline=constant,
            baseline_qualified=base['rmse']<constant['rmse'],qualification='评价集 RMSE 优于仅用训练集目标均值预测；必要的基线检查，不代表任务已达到实际部署要求',
            train_rows=len(tr),evaluation_rows=len(te)),timings_seconds=dict(total=time.perf_counter()-start))
    except Exception as e:us.update(identity,status='failed',error=e.message if isinstance(e,InputError) else f'用途任务异常：{type(e).__name__}',timings_seconds=dict(total=time.perf_counter()-start))


def prepare_runs(store,us,plan_id,task_id,spec):
    records=us.records(plan_id);task=next((r for r in records if r['id']==task_id and r['kind']=='task'),None)
    if not task or task['status']!='completed':raise InputError('须先完成当前方案的模型准备',409)
    links={x['record']['id']:x['record'] for x in results_for_plan(store,plan_id)}
    for i in spec.execution_ids:
        if i not in links or links[i]['status']!='completed':raise InputError('须选择当前方案已完成的水印执行记录')
    output=[]
    for i in spec.execution_ids:
        record=links[i]
        c=dict(task_id=task_id,task_sha256=task['record_sha256'],execution_id=i,execution_sha256=record['record_sha256'],
            watermark_sha256=next(a['sha256'] for a in record['artifacts'] if a['name']=='watermarked.csv'),sources=sources())
        r,reused=us.reserve('evaluation',c,plan_id);output.append(dict(record=r,reused=reused))
    return output


def evaluate(store,us,identity):
    r=us.run(identity)
    if r['status']!='running':return
    start=time.perf_counter()
    try:
        c=r['condition'];task=us.run(c['task_id']);tc=task['condition'];execution=store.execution(c['execution_id'])
        if c['sources']!=sources() or task['record_sha256']!=c['task_sha256'] or execution['record_sha256']!=c['execution_sha256']:raise InputError('用途评价依赖发生变化')
        original=store.raw_dataset(tc['dataset']['id']);marked=store.artifact(execution['id'],'watermarked.csv')
        if sha(original)!=tc['dataset']['sha256'] or sha(marked)!=c['watermark_sha256']:raise InputError('用途评价数据哈希不匹配')
        x,y=matrix(original,tc['features'],tc['target']);xm,ym=matrix(marked,tc['features'],tc['target'])
        if x.shape!=xm.shape or not np.array_equal(y,ym):raise InputError('任务记录数量或目标被修改')
        model=json.loads(us.artifact(task['id'],'model.json'));te=np.array(model['evaluation_rows']);p0=predict(model,x[te]);p1=predict(model,xm[te])
        m0=metrics(y[te],p0);m1=metrics(y[te],p1)
        stream=io.StringIO();w=csv.writer(stream);w.writerow(['row_index','target','original_prediction','watermarked_prediction'])
        w.writerows(zip(te,y[te],p0,p1));arts=[us.save_artifact(identity,'predictions.csv',stream.getvalue().encode())]
        changed=np.any(x[te]!=xm[te],axis=1)
        us.update(identity,status='completed',phase='completed',artifacts=arts,metrics=dict(original=m0,watermarked=m1,
            rmse_increase=m1['rmse']-m0['rmse'],mae_increase=m1['mae']-m0['mae'],prediction_delta_rmse=float(np.sqrt(np.mean((p1-p0)**2))),
            evaluation_rows=len(te),changed_task_input_rows=int(changed.sum()),carrier_used_by_task=execution['field'] in tc['features'],
            interpretation='任务评价输入未改变，不能归因于算法更优' if not changed.any() else '固定模型、相同评价记录，原始数据到保存水印数据的总影响'),
            timings_seconds=dict(total=time.perf_counter()-start))
    except Exception as e:us.update(identity,status='failed',error=e.message if isinstance(e,InputError) else f'用途评价异常：{type(e).__name__}',timings_seconds=dict(total=time.perf_counter()-start))


def joint(store,us,rs,plan_id,task_id,attack_plan_id=None):
    plan=store.plan(plan_id);records=us.records(plan_id);task=next((r for r in records if r['id']==task_id and r['kind']=='task'),None)
    if not task:raise InputError('用途任务不属于当前方案',404)
    protection=None
    if attack_plan_id:
        protection=robustness.assessment(store,rs,attack_plan_id)
        if protection['attack_plan']['plan_id']!=plan_id:raise InputError('攻击计划不属于当前方案')
    links=results_for_plan(store,plan_id);rows=[]
    for candidate in plan['candidates']:
        cl=[l for l in links if l['candidate_id']==candidate['id']] or [None]
        for link in cl:
            r=link['record'] if link else None;checks=[];measured=None
            checks.append(dict(item='字段与无攻击恢复',status='met' if link and link['assessment'] and link['assessment']['basic_checks_passed'] else 'not_met' if candidate['status']=='blocked' or link and link['assessment'] else 'not_evaluated'))
            cells=[]
            if protection and r:
                pr=next((p for p in protection['rows'] if p['execution_id']==r['id']),None)
                checks.append(dict(item='攻击要求',status=pr['status'] if pr else 'not_evaluated'));cells=pr['conditions'] if pr else []
            elif protection or plan['spec']['protection']['attacks']:
                checks.append(dict(item='攻击要求',status='not_evaluated'))
            if r:
                measured=next((m for m in records if m['kind']=='evaluation' and m['condition']['execution_id']==r['id'] and m['condition']['task_id']==task_id),None)
            checks.append(dict(item='任务基线检查',status='met' if task['status']=='completed' and task['metrics']['baseline_qualified'] else 'not_evaluated'))
            threshold=plan['spec']['utility']['task_loss_max']
            checks.append(dict(item='任务 RMSE 增量',status=('met' if threshold is None or measured['metrics']['rmse_increase']<=threshold else 'not_met') if measured and measured['status']=='completed' else 'not_evaluated'))
            if plan['spec']['utility']['nrmse_max'] is not None:checks.append(dict(item='NRMSE（未接入）',status='not_evaluated'))
            statuses=[c['status'] for c in checks]
            status='not_met' if 'not_met' in statuses else 'met' if all(s=='met' for s in statuses) else 'not_evaluated'
            rows.append(dict(candidate=candidate,execution_id=r['id'] if r else None,condition=r['condition'] if r else None,
                clean_ber=r['metrics']['recovery']['ber'] if r and r['metrics'] else None,conditions=cells,utility=measured,
                status=status,checks=checks,reason='满足本次已登记要求' if status=='met' else '；'.join(c['item']+('未满足' if c['status']=='not_met' else '尚不能判定') for c in checks if c['status']!='met')))
    return Store.signed_record(dict(plan_id=plan_id,task=task,attack_plan_id=attack_plan_id,rows=rows,rmse_increase_max=threshold,
        protection_scope='指定攻击计划中的条件' if protection else '候选方案中的条件；未选攻击计划时不复用其他攻击结果',
        scope='仅已测配置、固定模型与评价集；无综合评分或未测参数推断'))
