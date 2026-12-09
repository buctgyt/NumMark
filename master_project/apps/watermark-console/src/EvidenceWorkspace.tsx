import {useEffect,useState} from 'react'
import type {AttackPlan,ExecutionLink,JointAssessment,SavedPlan} from './api'
import SelectionFlow from './SelectionFlow'
import {fmt} from './model'
import './selection.css'

type CaseSummary={id:string;title:string;description:string}
type CaseData=CaseSummary&{limitations:string[];defaultView:string;sources:{path:string;sha256:string}[];plan:SavedPlan;records:ExecutionLink[];views:{id:string;label:string;attackPlan:AttackPlan;joint:JointAssessment}[]}
async function read<T,>(name:string):Promise<T>{const r=await fetch(`./data/selection-cases/${name}.json`,{cache:'no-cache'});if(!r.ok)throw Error('无法读取已保存案例，请刷新或检查部署文件。');return r.json()}
export default function EvidenceWorkspace({caseId}:{caseId:string}){
 const [list,setList]=useState<CaseSummary[]>([]),[data,setData]=useState<CaseData|null>(null),[view,setView]=useState(''),[error,setError]=useState('')
 useEffect(()=>{let active=true;setData(null);setError('');read<CaseSummary[]>('index').then(async items=>{if(!active)return;setList(items);const item=items.find(c=>c.id===caseId);if(!item)throw Error('没有这个已有实验案例，请选择 Wine、Energy 或 Bike。');const next=await read<CaseData>(item.id);if(active){setData(next);setView(next.defaultView)}}).catch(e=>{if(active)setError(e.message)});return()=>{active=false}},[caseId])
 const chosen=data?.views.find(v=>v.id===view),task=chosen?.joint.task
 return <main className="evidence-workspace"><header className="evidence-header"><div><a className="evidence-case-link" href="#new/data">← 返回新数据工作区</a><h1>已有实验结果 · 可视化选择</h1><p>使用已保存的实测记录，逐步查看方法与参数的保留依据。</p></div><a href="#data">历史原型</a></header>
 <div className="evidence-notice">只读案例：此处不会执行嵌入、攻击或模型训练，也不会替代新上传数据的评价结果。</div>
 <div className="evidence-selectors"><label>已有数据集<select aria-label="已有结果数据集" value={caseId} onChange={e=>{location.hash=`cases/${e.target.value}`}}>{list.map(c=><option key={c.id} value={c.id}>{c.title}</option>)}</select></label>{data&&<label>比较条件<select aria-label="已有结果比较条件" value={view} onChange={e=>setView(e.target.value)}>{data.views.map(v=><option key={v.id} value={v.id}>{v.label}</option>)}</select></label>}</div>
 {error&&<p role="alert">{error}</p>}{!data&&!error&&<p role="status">正在读取保存结果……</p>}
 {data&&<><h2>{data.title}</h2><p>{data.description}</p>{task?.metrics&&<p>模型原始 RMSE {fmt(task.metrics.original.rmse,6)} · 均值基线 RMSE {fmt(task.metrics.constant_baseline?.rmse,6)} · R² {fmt(task.metrics.original.r2,6)} · {task.metrics.baseline_qualified?'通过均值基线检查':'未通过均值基线检查'}</p>}
 <details className="evidence-notice"><summary>比较范围与结果来源</summary><ul>{data.limitations.map(t=><li key={t}>{t}</li>)}</ul>{data.sources.map(s=><p key={s.path}>{s.path}<br/>SHA-256：{s.sha256}</p>)}<p>每个 BER 条件只有一次测量；BER 包含擦除位，不表示重复试验的成功概率。</p></details>
 {chosen&&<SelectionFlow key={`${data.id}:${view}`} plan={data.plan} records={data.records} result={chosen.joint} attackPlan={chosen.attackPlan} readOnly/>}</>}
 </main>
}
