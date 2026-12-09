import SelectionFlow from './SelectionFlow'
import {useCallback,useEffect,useState} from 'react'
import {utilityApi,robustnessApi,type UtilityRecord,type JointAssessment,type SavedPlan,type ExecutionLink,type AttackPlan} from './api'
import {Button} from './components/ui/button'
import {Input} from './components/ui/input'
import {fmt} from './model'

const label:Record<string,string>={met:'满足要求',not_met:'不满足要求',not_evaluated:'尚不能判定',running:'执行中',completed:'已完成',failed:'执行失败',interrupted:'已中断'}
export default function UtilityPanel({plan,records}:{plan:SavedPlan;records:ExecutionLink[]}){
 const [items,setItems]=useState<UtilityRecord[]>([]),[task,setTask]=useState(''),[attack,setAttack]=useState(''),[attacks,setAttacks]=useState<AttackPlan[]>([])
 const [model,setModel]=useState('extra_trees'),[fraction,setFraction]=useState(.7),[time,setTime]=useState('')
 const [result,setResult]=useState<JointAssessment|null>(null),[error,setError]=useState(''),[busy,setBusy]=useState(false),[notice,setNotice]=useState('')
 const refresh=useCallback(async()=>{const [u,a]=await Promise.all([utilityApi.records(plan.id),robustnessApi.plans(plan.id)]);setItems(u.records);setAttacks(a.plans)},[plan.id])
 useEffect(()=>{void refresh().catch(e=>setError(e.message))},[refresh,records])
 const running=items.some(r=>r.status==='running')
 useEffect(()=>{if(!running)return;const t=setInterval(()=>void refresh().catch(e=>setError(e.message)),1500);return()=>clearInterval(t)},[running,refresh])
 const tasks=items.filter(r=>r.kind==='task'),current=tasks.find(t=>t.id===task)
 const load=useCallback(async()=>{if(task){const value=await utilityApi.joint(plan.id,task,attack);setResult(value)}},[plan.id,task,attack])
 useEffect(()=>{let active=true;setResult(null);if(task)utilityApi.joint(plan.id,task,attack).then(v=>{if(active)setResult(v)}).catch(e=>{if(active)setError(e.message)});return()=>{active=false}},[plan.id,task,attack,items,records])
 async function prepare(){setBusy(true);setError('');try{const r=await utilityApi.task(plan.id,model,fraction,time?'time_order':'row_order',time||null);setTask(r.record.id);setNotice(r.reused?'复用已登记模型任务。':'模型任务已登记；只在原始训练集拟合。');await refresh()}catch(e){setError((e as Error).message)}finally{setBusy(false)}}
 async function evaluate(){setBusy(true);setError('');try{const ids=records.filter(r=>r.record.status==='completed').map(r=>r.record.id);const r=await utilityApi.run(plan.id,task,ids);setNotice(`新增 ${r.submitted.filter(x=>!x.reused).length} 条用途评价，其余复用；没有重新嵌入水印。`);await refresh();await load()}catch(e){setError((e as Error).message)}finally{setBusy(false)}}
 const n=records.filter(r=>r.record.status==='completed').length
 return <section className="panel utility-panel" data-testid="utility-panel"><div className="panel-head"><div><h2>下游用途评价与联合筛选</h2><p>固定模型比较原始与水印输入；与上方同一批执行记录关联。</p></div></div>
 {plan.spec.utility.downstream_task!=='regression'?<p className="execution-note">当前在线任务支持回归。请在“数据与需求”登记回归目标、输入列及允许的 RMSE 增量，再保存方案。其他用途任务未接入，不能据此判为通过。</p>:<>
 <p className="caption">目标：{plan.spec.utility.target_column}；输入：{plan.spec.utility.feature_columns.join('、')}。模型仅在原始训练集训练，评价集同时用于原始和水印分支，不重新训练水印模型。</p>
 <fieldset className="parameter-controls" disabled={busy||running}><label>准备任务的模型<select aria-label="用途模型" value={model} onChange={e=>setModel(e.target.value)}><option value="extra_trees">Extra Trees 回归（100 棵树）</option><option value="ridge">Ridge 回归（α=1）</option></select></label><label>训练集比例<Input aria-label="用途训练比例" type="number" min="0.5" max="0.9" step="0.05" value={Number.isFinite(fraction)?fraction:''} onChange={e=>setFraction(e.target.value===''?NaN:Number(e.target.value))}/></label><label>划分顺序<select aria-label="用途划分顺序" value={time} onChange={e=>setTime(e.target.value)}><option value="">按当前行序：前段训练，后段评价</option>{plan.spec.fields.filter(f=>f.role==='time'&&f.permission==='protect').map(f=><option value={f.name} key={f.name}>按 {f.name} 时间先后</option>)}</select></label><Button onClick={prepare} disabled={!Number.isFinite(fraction)||fraction<.5||fraction>.9}>准备固定模型</Button></fieldset>
 <p className="caption">先确认数据顺序适合当前任务；时间数据请选择已保护的时间列。同一时间不会跨训练与评价集。固定种子 20261114，不搜索模型参数。</p>
 <div className="parameter-controls"><label>已登记模型<select aria-label="已登记用途任务" value={task} onChange={e=>{setTask(e.target.value);const t=tasks.find(t=>t.id===e.target.value);if(t){setModel(t.condition.model);setFraction(t.condition.train_fraction);setTime(t.condition.time_column||'')}}}><option value="">请选择模型任务</option>{tasks.map(t=><option key={t.id} value={t.id}>{t.condition.model} · {label[t.status]||t.status} · {t.id.slice(0,10)}</option>)}</select></label><label>用于联合筛选的攻击计划<select aria-label="联合筛选攻击计划" value={attack} onFocus={()=>void refresh().catch(e=>setError(e.message))} onChange={e=>setAttack(e.target.value)}><option value="">未选择（有攻击要求时不能判为全部通过）</option>{attacks.map(a=><option key={a.id} value={a.id}>{a.requirements.length} 项条件 · {a.id.slice(0,10)}</option>)}</select></label></div>
 {current?.metrics&&<p className="execution-note">原始 RMSE：{fmt(current.metrics.original.rmse,6)}；训练均值预测 RMSE：{fmt(current.metrics.constant_baseline?.rmse,6)}。{current.metrics.baseline_qualified?'已优于均值基线，实际任务可用性仍需结合场景判断。':'未优于均值基线，本任务暂不能支持用途保持结论。'}</p>}
 {current?.error&&<p role="alert">{current.error}</p>}
 <div className="execution-downloads"><Button disabled={busy||running||current?.status!=='completed'||!n||n>16} onClick={evaluate}>评价当前比较组（{n} 组）</Button><Button variant="outline" onClick={()=>void refresh().then(load).catch(e=>setError(e.message))}>刷新结果</Button>{task&&<a href={utilityApi.exportUrl(plan.id,task,attack)}>下载联合筛选报告</a>}</div>
 {n>16&&<p className="execution-note">一次最多评价 16 组配置，请缩小候选范围。</p>}
 {result&&<SelectionFlow key={`${plan.id}:${task}:${attack}:${records.map(r=>r.record.id).join(',')}`} plan={plan} result={result} records={records} attackPlan={attacks.find(a=>a.id===attack)}/>}
 {current?.artifacts.map(a=><a key={a.name} href={utilityApi.artifactUrl(current.id,a.name)}>下载固定模型及训练／评价行索引（JSON）</a>)}
 </>}{error&&<p className="execution-error" role="alert">{error}</p>}{notice&&<p role="status" className="execution-note">{notice}</p>}
 </section>
}
