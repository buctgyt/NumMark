import {useRef,useState} from 'react'
import type {AttackPlan,ExecutionLink,JointAssessment,SavedPlan} from './api'
import {api,robustnessApi,utilityApi} from './api'
import {Button} from './components/ui/button'
import {fmt,saveJSON} from './model'
import {analyzeSelection,attackNames,conditionKey,countStates,excluded,finite,stages,stateNames,type EvidenceState,type SelectionRow} from './selection'
import './selection.css'

const number=(v:unknown)=>finite(v)?fmt(v,8):'未测'
const percent=(v:unknown)=>finite(v)?`${fmt(v*100,4)}%`:'未测'
const title=(r:SelectionRow)=>`${r.row.candidate.method} · ${r.row.candidate.parameters.strength??'未登记'} · ${r.row.candidate.field||'无载体'}`
function State({state}:{state:EvidenceState}){return <span className={`selection-status status-${state}`}>{stateNames[state]}</span>}
type Metric='rmse'|'relative'|'prediction'
function utilityValue(r:SelectionRow,metric:Metric):number|null {
 const u=r.row.utility
 if(u?.status!=='completed'||!u.metrics)return null
 if(metric==='prediction')return u.metrics.prediction_delta_rmse??null
 if(metric==='relative')return u.metrics.original.rmse>0&&finite(u.metrics.rmse_increase)?100*u.metrics.rmse_increase/u.metrics.original.rmse:null
 return u.metrics.rmse_increase??null
}
function protectionValue(r:SelectionRow,condition:string):number|null {
 if(condition==='clean')return r.execution?.record.status==='completed'&&finite(r.row.clean_ber)?r.row.clean_ber:null
 const cell=r.row.conditions.find(c=>conditionKey(c)===condition)
 return cell&&(cell.status==='met'||cell.status==='not_met')&&finite(cell.ber)?cell.ber:null
}
function Dot({x,y,row,selected,onSelect,tooltip}:{x:number;y:number;row:SelectionRow;selected:boolean;onSelect:()=>void;tooltip:string}){
 const state=row.cumulative[3].state,known=state==='met'||excluded(state)
 const props={tabIndex:0,role:'button',onClick:onSelect,onKeyDown:(e:React.KeyboardEvent)=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();onSelect()}},'aria-label':`选择 ${title(row)}`,'aria-pressed':selected,className:`selection-point ${selected?'selected':''}`}
 return <g {...props}><title>{title(row)} · {stateNames[state]} · {tooltip}</title>{known?<circle cx={x} cy={y} r={selected?7:5} fill={state==='met'?'#246b65':'white'} stroke={selected?'#152e2d':'#60747b'} strokeWidth={selected?3:1.7}/>:<rect x={x-5} y={y-5} width={10} height={10} fill="white" stroke={selected?'#152e2d':'#60747b'} strokeDasharray="2 2" strokeWidth={selected?3:1.5}/>}</g>
}
function AxisChart({rows,xValue,yValue,xLabel,yLabel,xLimit,yLimit,selected,pick,lines=false,ber=false}:{rows:SelectionRow[];xValue:(r:SelectionRow)=>number|null;yValue:(r:SelectionRow)=>number|null;xLabel:string;yLabel:string;xLimit:number|null;yLimit:number|null;selected:string;pick:(r:SelectionRow)=>void;lines?:boolean;ber?:boolean}){
 const all=rows.map(r=>({r,x:xValue(r),y:yValue(r)})),points=all.filter((p):p is {r:SelectionRow;x:number;y:number}=>finite(p.x)&&finite(p.y))
 const xs=all.map(p=>p.x).filter(finite),ys=points.map(p=>p.y)
 const xmin=Math.min(0,...xs,xLimit??0),xmax=Math.max(...xs,xLimit??0,xmin+1e-9),xspan=xmax-xmin||1
 const ymin=ber?0:Math.min(0,...ys,yLimit??0),ymax=ber?1:Math.max(...ys,yLimit??0,ymin+1e-9),yspan=ymax-ymin||1
 const X=(v:number)=>74+(v-xmin)/xspan*470,Y=(v:number)=>242-(v-ymin)/yspan*190
 return <div className="selection-chart"><svg viewBox="0 0 610 315" role="img" aria-label={`${xLabel}与${yLabel}`}>
  {xLimit!=null&&yLimit!=null&&<rect x={74} y={Y(Math.min(yLimit,ymax))} width={Math.max(0,X(Math.min(xLimit,xmax))-74)} height={Math.max(0,242-Y(Math.min(yLimit,ymax)))} fill="#edf5f2"/>}
  {[0,.25,.5,.75,1].map(v=><g key={v}><line x1={74} x2={544} y1={242-v*190} y2={242-v*190} stroke="#e1e7e5"/><text x={65} y={246-v*190} textAnchor="end">{ber?fmt((ymin+v*yspan)*100,2):fmt(ymin+v*yspan,5)}</text></g>)}
  {[0,.5,1].map(v=><text key={v} x={74+470*v} y={265} textAnchor="middle">{fmt(xmin+xspan*v,5)}</text>)}
  <text x={74} y={24}>{yLabel}</text><text x={305} y={300} textAnchor="middle">{xLabel}</text>
  {xLimit!=null&&<line x1={X(xLimit)} x2={X(xLimit)} y1={52} y2={242} stroke="#263c3b" strokeDasharray="5 4"><title>用途阈值 {xLimit}</title></line>}
  {yLimit!=null&&<line x1={74} x2={544} y1={Y(yLimit)} y2={Y(yLimit)} stroke="#263c3b" strokeDasharray="5 4"><title>指标阈值 {yLimit}</title></line>}
  {lines&&all.map((p,i)=>i>0&&finite(p.x)&&finite(p.y)&&finite(all[i-1].x)&&finite(all[i-1].y)?<line key={p.r.id} x1={X(all[i-1].x!)} y1={Y(all[i-1].y!)} x2={X(p.x)} y2={Y(p.y)} stroke="#809c98" strokeWidth={1.5}/>:null)}
  {points.map(p=><Dot key={p.r.id} x={X(p.x)} y={Y(p.y)} row={p.r} selected={p.r.id===selected} onSelect={()=>pick(p.r)} tooltip={`${xLabel}: ${number(p.x)}；${yLabel}: ${number(ber?p.y*100:p.y)}`}/>)}
  {!points.length&&<text x={305} y={150} textAnchor="middle">没有可绘制的实测值</text>}
 </svg><p className="selection-caption">{points.length} / {rows.length} 组有成对实测值。{rows.length>points.length?'其余状态见矩阵，未填成0。':''}{lines?'仅连接相邻已测点，不推断未测参数。':''}</p></div>
}

export default function SelectionFlow({plan,result,records,attackPlan,readOnly=false}:{plan:SavedPlan;result:JointAssessment;records:ExecutionLink[];attackPlan?:AttackPlan;readOnly?:boolean}){
 const [selected,setSelected]=useState(''),[step,setStep]=useState(3),[filter,setFilter]=useState('all'),[focusStep,setFocusStep]=useState<number|null>(null)
 const [field,setField]=useState(''),[method,setMethod]=useState(''),[condition,setCondition]=useState(attackPlan?.requirements.length?conditionKey(attackPlan.requirements[attackPlan.requirements.length-1]):'clean'),[metric,setMetric]=useState<Metric>('rmse')
 const [preview,setPreview]=useState(false),[rmse,setRmse]=useState(result.rmse_increase_max==null?'':String(result.rmse_increase_max)),[ber,setBer]=useState<Record<string,string>>({})
 const detailRef=useRef<HTMLElement>(null)
 const requirements=attackPlan?.requirements||[],limit=result.rmse_increase_max
 const rmseNumber=rmse.trim()===''?null:Number(rmse)
 const previewValid=(!preview)||((rmseNumber===null||finite(rmseNumber)&&rmseNumber>=0)&&requirements.every(q=>{const s=ber[conditionKey(q)]??String(q.ber_max*100);return s.trim()!==''&&finite(Number(s))&&Number(s)>=0&&Number(s)<=100}))
 const previewRules=preview&&previewValid?{rmse:rmseNumber,ber:Object.fromEntries(requirements.map(q=>[conditionKey(q),Number(ber[conditionKey(q)]??q.ber_max*100)/100]))}:undefined
 const analyzed=analyzeSelection(plan,result,records,attackPlan,previewRules)
 const rows=analyzed.filter(r=>filter==='all'||(filter==='met'?r.cumulative[step].state==='met':filter==='excluded'?excluded(r.cumulative[step].state):!excluded(r.cumulative[step].state)&&r.cumulative[step].state!=='met'))
 const chosen=analyzed.find(r=>r.id===selected)||rows[0]||analyzed[0]
 const fields=[...new Set(analyzed.map(r=>r.row.candidate.field).filter(Boolean))] as string[],carrier=fields.includes(field)?field:fields[0]
 const sameField=analyzed.filter(r=>r.row.candidate.field===carrier),methods=[...new Set(sameField.map(r=>r.row.candidate.method))],chosenMethod=methods.includes(method)?method:methods[0]
 const conditionOptions=[{key:'clean',name:'无攻击',limit:0},...requirements.map(q=>({key:conditionKey(q),name:`${attackNames[q.attack]} ${q.intensity_percent}%`,limit:previewRules?.ber[conditionKey(q)]??q.ber_max}))]
 const currentCondition=conditionOptions.find(c=>c.key===condition)||conditionOptions[0]
 const metricName=metric==='rmse'?'RMSE增量（目标列单位）':metric==='relative'?'RMSE相对增量（%）':'预测输出差RMSE（目标列单位）'
 const effectiveLimit=previewRules?previewRules.rmse:limit
 const metricLimit=metric==='prediction'||effectiveLimit===null?null:metric==='relative'?(result.task.metrics?.original.rmse?100*effectiveLimit/result.task.metrics.original.rmse:null):effectiveLimit
 const parameterRows=sameField.filter(r=>r.row.candidate.method===chosenMethod).sort((a,b)=>a.row.candidate.parameters.strength-b.row.candidate.parameters.strength)
 function pick(r:SelectionRow,at?:number){setSelected(r.id);setField(r.row.candidate.field||'');setMethod(r.row.candidate.method);setFocusStep(at??null)}
 function showEvidence(r:SelectionRow,at?:number){pick(r,at);requestAnimationFrame(()=>detailRef.current?.scrollIntoView({behavior:'smooth',block:'nearest'}))}
 function reset(){setPreview(false);setRmse(limit===null?'':String(limit));setBer({})}
 function exportView(){if(!previewValid)return;saveJSON('选择流程'+(preview?'_阈值预览':'_已保存要求')+'.json',{kind:preview?'local_threshold_preview':'saved_evidence_view',not_saved:preview,data_sha256:plan.dataset.sha256,plan_id:plan.id,task_id:result.task.id,attack_plan_id:attackPlan?.id??null,preview_rules:previewRules??null,original_rules:{rmse:limit,attacks:requirements},rows:analyzed.map(r=>({candidate:r.row.candidate,execution_id:r.row.execution_id,execution_record_sha256:r.execution?.record.record_sha256??null,condition:r.execution?.record.condition??null,steps:r.steps,cumulative:r.cumulative,clean_ber:r.row.clean_ber,attacks:r.row.conditions.map(c=>({attack:c.attack,intensity_percent:c.intensity_percent,ber:c.ber,status:c.status,record_id:c.record?.id??null})),utility:r.row.utility?.metrics??null})),new_experiments:0})}
 const candidate=chosen?.row.candidate,execution=chosen?.execution?.record,metrics=chosen?.row.utility?.metrics
 return <section className="selection-flow" data-testid="selection-flow">
  <div className="selection-heading"><div><h2>可视化选择流程</h2><p>查看候选如何变化，点击配置或状态查看实测依据。</p></div><Button variant="outline" onClick={exportView} disabled={!previewValid}>导出当前选择依据</Button></div>
  <div className="selection-context"><span>目标：{plan.spec.utility.target_column}</span><span>模型：{result.task.condition.model}</span><span>攻击：{attackPlan?requirements.map(q=>`${attackNames[q.attack]}${q.intensity_percent}%`).join('、'):'未选择攻击计划'}</span><span>{readOnly?'已有实验 · 只读测量':'当前方案 · 实测记录'}</span></div>
  <details className="selection-preview"><summary>预览不同阈值下的选择</summary><p>仅重新判定已有测量，不保存需求、不执行实验。图中选择的单个攻击条件不会改变这里的全部筛选要求。</p><label className="selection-toggle"><input type="checkbox" checked={preview} onChange={e=>setPreview(e.target.checked)} aria-label="启用阈值预览"/>启用本地阈值预览</label>
   <fieldset disabled={!preview}><label>RMSE增量上限（目标列单位；留空不设限）<input aria-label="预览RMSE增量上限" type="number" min="0" step="any" value={rmse} onChange={e=>setRmse(e.target.value)}/></label>{requirements.map(q=><label key={conditionKey(q)}>{attackNames[q.attack]} {q.intensity_percent}% 的BER上限（%）<input type="number" min="0" max="100" step="any" aria-label={`预览${q.attack}${q.intensity_percent}BER上限`} value={ber[conditionKey(q)]??q.ber_max*100} onChange={e=>setBer(old=>({...old,[conditionKey(q)]:e.target.value}))}/></label>)}</fieldset><Button variant="outline" onClick={reset}>恢复已保存要求</Button>
  </details>
  {preview&&<p role="status" className="selection-preview-notice">阈值预览中：下方结果尚未保存为需求；原始测量与已保存结论不变。</p>}
  {!previewValid?<p role="alert" className="selection-error">阈值无效：RMSE上限须为空或非负有限数；BER上限须在0—100%之间。请修正后查看判定。</p>:<>
  <div className="selection-stages" aria-label="逐步筛选">{stages.map((name,i)=>{const counts=countStates(analyzed,i);return <button key={name} className={i===step?'active':''} onClick={()=>{setStep(i);setFilter('all')}} aria-pressed={i===step} data-testid={`selection-stage-${i}`}><span>{i+1} · {name}</span><strong>{counts.met}<small>组保留</small></strong><span>{counts.excluded} 组排除 · {counts.unresolved} 组待确认</span></button>})}</div>
  <p className="selection-caption">每步显示累计判定，分母为当前比较组的全部 {analyzed.length} 组候选。排除仅包含前置不符或实测不满足；缺证据、接口不支持、执行失败和中断计入待确认。</p>
  <div className="selection-methods">{[...new Set(analyzed.map(r=>r.row.candidate.method))].map(m=>{const c=countStates(analyzed.filter(r=>r.row.candidate.method===m),step);return <div key={m}><strong>{m}</strong><span>{c.met} 组保留 · {c.excluded} 组排除 · {c.unresolved} 组待确认</span></div>})}</div>
  <div className="selection-toolbar"><label>查看“{stages[step]}”之后的配置<select aria-label="筛选配置状态" value={filter} onChange={e=>setFilter(e.target.value)}><option value="all">全部配置</option><option value="met">保留</option><option value="excluded">排除</option><option value="unresolved">待确认</option></select></label><span>● 满足全部要求　○ 已确认不满足　□ 待确认</span></div>
  <div className="selection-evidence-layout"><div className="selection-matrix table-scroll"><table data-testid="joint-results"><thead><tr><th>方法 · 参数 · 字段</th>{stages.map(s=><th key={s}>{s}</th>)}<th>{stages[step]}后</th></tr></thead><tbody>{rows.map(r=><tr key={r.id} className={r.id===chosen?.id?'selected':''} data-selection-id={r.id}><td><button className="selection-config" aria-label={`查看依据 ${title(r)}`} onClick={()=>showEvidence(r)}>{r.row.candidate.method} · {r.row.candidate.parameters.strength??'未登记'}<small>{r.row.candidate.field||'无可用字段'}</small></button></td>{r.steps.map((v,i)=><td key={i}><button onClick={()=>showEvidence(r,i)} aria-label={`${title(r)} ${stages[i]} ${stateNames[v.state]}`} title={v.reason}><State state={v.state}/>{i===1&&finite(protectionValue(r,'clean'))&&<small>{percent(protectionValue(r,'clean'))}</small>}{i===3&&finite(r.row.utility?.metrics?.rmse_increase)&&<small>ΔRMSE {number(r.row.utility?.metrics?.rmse_increase)}</small>}</button></td>)}<td><State state={r.cumulative[step].state}/></td></tr>)}</tbody></table>{!rows.length&&<p className="selection-empty">此阶段没有符合当前显示条件的配置。</p>}</div>
   {chosen&&<aside ref={detailRef} className="selection-detail" data-testid="selection-detail" aria-label="配置证据"><h3>{title(chosen)}</h3><p>全部要求：<State state={chosen.cumulative[3].state}/></p><p className="selection-caption">{chosen.cumulative[3].reason}</p>
    {chosen.steps.map((v,i)=><div key={i} className={`selection-evidence-step ${focusStep===i?'focused':''}`}><strong>{i+1} · {stages[i]} <State state={v.state}/></strong><p>{v.reason}</p></div>)}
    <details open={focusStep===0}><summary>字段与预算检查项</summary>{candidate?.checks.map((c,i)=><p key={i}>{c.status==='pass'?'通过':'待处理'}：{c.reason}</p>)}</details>
    <details open={focusStep===2}><summary>逐攻击实测依据</summary>{requirements.length?requirements.map(q=>{const c=chosen.row.conditions.find(c=>conditionKey(c)===conditionKey(q));return <div key={conditionKey(q)}><strong>{attackNames[q.attack]} {q.intensity_percent}%</strong><p>BER：{c&&finite(c.ber)?percent(c.ber):c?stateNames[c.status as EvidenceState]||'缺少证据':'缺少证据'}；上限 {percent(previewRules?.ber[conditionKey(q)]??q.ber_max)}</p><p>{preview&&c?'原记录说明：':''}{c?.reason||'没有当前配置的攻击测量'}</p>{c?.record&&<><p>记录：{c.record.id}</p>{c.record.selection_summary&&<p>实际影响 {c.record.selection_summary.affected_rows} / {c.record.selection_summary.original_rows} 行</p>}{!readOnly&&c.record.artifacts.map(a=><a key={a.name} href={robustnessApi.artifactUrl(c.record!.id,a.name)}>{a.name}</a>)}</>}</div>}):<p>未选择攻击计划；当前是否需要攻击评价见上方判定。</p>}</details>
    <details open={focusStep===3}><summary>用途与实际改动</summary>{metrics?<><p>RMSE：{number(metrics.original.rmse)} → {number(metrics.watermarked?.rmse)}</p><p>RMSE增量：{number(metrics.rmse_increase)}</p><p>预测输出差RMSE：{number(metrics.prediction_delta_rmse)}</p><p>{metrics.changed_task_input_rows} / {metrics.evaluation_rows} 行任务输入改变</p><p>{metrics.interpretation}</p></>:<p>{chosen.row.utility?.error||'尚无用途测量'}</p>}{(chosen.execution?.assessment?.distortion||execution?.metrics?.distortion)?.per_column.filter(c=>c.field===candidate?.field).map(c=><p key={c.field}>载体 {c.field}：修改 {c.changed_cells} 个值；MSE {number(c.mse)}；最大改变量 {number(c.max_abs_change)}；预算 {number(c.budget)}</p>)}<p>模型读取：{result.task.condition.features.join('、')}</p></details>
    <details><summary>数据与记录追溯</summary><p>数据 SHA-256：{plan.dataset.sha256}</p><p>方案：{plan.id}</p><p>固定模型：{result.task.id}</p><p>执行：{execution?.id||'没有执行记录'}</p>{execution&&<><p>执行记录 SHA-256：{execution.record_sha256}</p><p>消息长度：{execution.condition.message_bits} bit；消息与密钥仅显示指纹，不显示原文。</p><p>消息指纹：{execution.condition.message_sha256}</p><p>密钥指纹：{execution.condition.key_sha256}</p></>}{readOnly?<p>本页为保存测量的只读副本，不调用线上数据库中的同名记录。</p>:<>{execution?.artifacts.map(a=><a key={a.name} href={api.artifactUrl(execution.id,a.name)}>{a.name}</a>)}{chosen.row.utility?.artifacts.map(a=><a key={a.name} href={utilityApi.artifactUrl(chosen.row.utility!.id,a.name)}>{a.name}</a>)}</>}</details>
   </aside>}
  </div>
  <div className="selection-heading"><div><h3>保护与用途对照</h3><p>图中实测点与上方配置联动；单个点的位置不代表满足全部要求。</p></div></div>
  <div className="selection-controls"><label>载体字段<select aria-label="可视化载体字段" value={carrier||''} onChange={e=>setField(e.target.value)}>{fields.map(f=><option key={f}>{f}</option>)}</select></label><label>图中保护条件<select aria-label="可视化保护条件" value={currentCondition.key} onChange={e=>setCondition(e.target.value)}>{conditionOptions.map(c=><option key={c.key} value={c.key}>{c.name}</option>)}</select></label><label>图中用途指标<select aria-label="可视化用途指标" value={metric} onChange={e=>setMetric(e.target.value as Metric)}><option value="rmse">RMSE增量</option><option value="relative">RMSE相对增量</option><option value="prediction">预测输出差RMSE</option></select></label></div>
  {chosen&&<div className="selection-current" role="status"><strong>当前选中：{title(chosen)}</strong><span>{currentCondition.name} BER：{percent(protectionValue(chosen,currentCondition.key))}</span><span>{metricName}：{number(utilityValue(chosen,metric))}</span><State state={chosen.cumulative[3].state}/><button onClick={()=>showEvidence(chosen)}>查看该配置完整依据 ↑</button></div>}
  <AxisChart rows={sameField} xValue={r=>utilityValue(r,metric)} yValue={r=>protectionValue(r,currentCondition.key)} xLabel={metricName} yLabel={`${currentCondition.name} BER（%）`} xLimit={metricLimit} yLimit={currentCondition.limit} selected={chosen?.id||''} pick={pick} ber/>
  <p className="selection-caption">虚线为已登记阈值（预览时使用预览值）。浅色区域只表示图中两个指标满足上限，仍须通过其他要求。预测输出差是诊断项，没有用途阈值。重叠点可在下方按钮中分别选择。</p>
  <div className="selection-point-list">{sameField.map(r=><button key={r.id} aria-pressed={r.id===chosen?.id} onClick={()=>pick(r)}>{r.row.candidate.method} · {r.row.candidate.parameters.strength??'未登记'}<small>{stateNames[r.cumulative[3].state]}</small></button>)}</div>
  <div className="selection-heading"><div><h3>参数收益与代价</h3><p>同一方法、同一字段、相同消息与密钥下比较已测参数。</p></div><label>参数曲线方法<select aria-label="参数曲线方法" value={chosenMethod||''} onChange={e=>setMethod(e.target.value)}>{methods.map(m=><option key={m}>{m}</option>)}</select></label></div>
  <div className="selection-plots"><AxisChart rows={parameterRows} xValue={r=>r.row.candidate.parameters.strength??null} yValue={r=>protectionValue(r,currentCondition.key)} xLabel={chosenMethod==='QIM'?'量化间隔（字段原始单位）':chosenMethod==='Shehab'?'单值修改幅度（字段原始单位）':'参数值'} yLabel={`${currentCondition.name} BER（%）`} xLimit={null} yLimit={currentCondition.limit} selected={chosen?.id||''} pick={pick} lines ber/>
   <AxisChart rows={parameterRows} xValue={r=>r.row.candidate.parameters.strength??null} yValue={r=>utilityValue(r,metric)} xLabel="已测参数值（字段原始单位）" yLabel={metricName} xLimit={null} yLimit={metricLimit} selected={chosen?.id||''} pick={pick} lines/>
  </div>
  <p className="selection-caption">共同单值修改预算：{number(plan.spec.fields.find(f=>f.name===carrier)?.max_abs_change)}（{carrier} 原始单位）。超预算参数保留在矩阵中，不作为已测点。方法参数含义不同，不跨方法连接参数曲线。</p>
 </>}
 </section>
}
