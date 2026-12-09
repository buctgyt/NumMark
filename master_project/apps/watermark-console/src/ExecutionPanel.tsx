import {useCallback,useEffect,useRef,useState} from 'react'
import {api,type ExecutionLink,type ExecutionRecord,type PlannedCandidate,type SavedPlan} from './api'
import {Button} from './components/ui/button'
import {Input} from './components/ui/input'
import {fmt} from './model'

export function executionGroup(r:ExecutionRecord){return JSON.stringify([r.condition.message_bits,r.condition.message_sha256,r.condition.key_sha256,r.condition.executor_sources])}
export function useExecutions(planId?:string){
 const [data,setData]=useState<{plan:string;items:ExecutionLink[]}>({plan:'',items:[]}),[error,setError]=useState('')
 const active=useRef(planId);active.current=planId
 const refresh=useCallback(async()=>{if(!planId)return;try{const r=await api.executions(planId);if(active.current===planId){setData({plan:planId,items:r.executions});setError('')}}catch(e){if(active.current===planId)setError((e as Error).message)}},[planId])
 useEffect(()=>{setError('');void refresh()},[refresh])
 const records=data.plan===planId?data.items:[]
 const running=records.some(r=>r.record.status==='running')
 useEffect(()=>{if(!running)return;const timer=setInterval(()=>void refresh(),1200);return()=>clearInterval(timer)},[running,refresh])
 return {records,error,refresh}
}

export function executionLabel(r:ExecutionRecord){
 if(r.status==='running')return '执行中'
 if(r.status==='failed')return '执行失败'
 if(r.status==='interrupted')return '执行中断'
 return r.basic_checks_passed?'无攻击与字段检查通过':'基础检查未通过'
}

export default function ExecutionPanel({plan,candidate,records,refresh,onGroup}:{plan:SavedPlan;candidate?:PlannedCandidate;records:ExecutionLink[];refresh:()=>Promise<void>;onGroup:(key:string)=>void}){
 const [message,setMessage]=useState(''),[key,setKey]=useState(''),[submitting,setSubmitting]=useState(false),[error,setError]=useState(''),[notice,setNotice]=useState(''),[selectedRun,setSelectedRun]=useState('')
 const related=records.filter(x=>x.candidate_id===candidate?.id)
 const link=related.find(x=>x.record.id===selectedRun)||related[0]
 const result=link?.record,assessment=link?.assessment
 const distortion=assessment?.distortion||result?.metrics?.distortion
 const eligible=candidate?.status==='pending_trial'
 async function run(){
  if(!candidate||submitting)return
  setError('');setNotice('')
  if(!/^[01]+$/.test(message)||message.length!==plan.spec.protection.message_bits){setError('请填写与方案长度一致的 0/1 原始消息位。');return}
  if(key.length<8||key.length>256){setError('密钥长度须为 8–256 个字符。');return}
  setSubmitting(true)
  try{const response=await api.execute(plan.id,candidate.id,message,key);setSelectedRun(response.record.id);onGroup(executionGroup(response.record));await refresh();setNotice(response.reused?'已复用相同条件的执行记录，没有重复嵌入。':'执行已提交，将保存水印数据并回读提取。')}
  catch(e){setError((e as Error).message)}finally{setSubmitting(false)}
 }
 return <section className="panel execution-panel" data-testid="execution-panel"><div className="panel-head"><div><h2>执行与实测结果</h2><p>{candidate?`${candidate.method} · ${candidate.field||'无载体'} · 参数 ${candidate.parameters.strength??'未接入'}`:'先选择候选配置'}。仅无攻击恢复与逐字段数值检查。</p></div></div>
 <div className="execution-form"><fieldset disabled={!eligible||submitting}><label>原始消息（{plan.spec.protection.message_bits} bit）<textarea aria-label="执行消息位" rows={3} value={message} onChange={e=>setMessage(e.target.value)} placeholder="填写 0 和 1，不附加 CRC 或纠错编码" maxLength={32768}/></label><div className="execution-form-row"><small>{message.length} / {plan.spec.protection.message_bits} bit</small><Button variant="outline" onClick={()=>setMessage('01'.repeat(Math.ceil(plan.spec.protection.message_bits/2)).slice(0,plan.spec.protection.message_bits))}>填入示例消息</Button></div><label>固定密钥<Input type="password" autoComplete="off" aria-label="执行密钥" value={key} maxLength={256} onChange={e=>setKey(e.target.value)} placeholder="8–256 个字符；比较配置时使用同一密钥"/></label><p className="execution-note">消息和密钥保存在本地数据库的私有配置中；下载报告仅包含指纹。相同条件复用已有记录。</p><Button onClick={run} disabled={!eligible||submitting||!message||!key}>{submitting?'正在提交…':'执行当前配置'}</Button></fieldset>
 {!eligible&&<p className="execution-note">当前候选未通过前置检查或接口未接入，不能执行。</p>}
 {error&&<p className="execution-error" role="alert">{error}</p>}{notice&&<p className="execution-note" role="status">{notice}</p>}</div>
 {related.length>0&&<div className="execution-selector"><label>执行记录<select aria-label="选择执行记录" value={result?.id||''} onChange={e=>setSelectedRun(e.target.value)}>{related.map(({record:r})=><option key={r.id} value={r.id}>{r.id.slice(0,10)} · {executionLabel(r)} · 消息 {r.condition.message_sha256.slice(0,6)}</option>)}</select></label></div>}
 {result?<div data-testid="execution-result" className="execution-result"><div className="execution-summary"><strong>{executionLabel({...result,basic_checks_passed:assessment?.basic_checks_passed??result.basic_checks_passed})}</strong><code data-testid="execution-id">{result.id}</code><span>阶段：{({queued:'等待执行',embedding:'嵌入',saving:'保存与回读',extracting:'提取',scoring:'评分',completed:'完成',interrupted:'中断'} as Record<string,string>)[result.phase]||result.phase}</span></div>
 {result.error&&<p className="execution-error" role="alert">{result.error}</p>}
 {result.metrics&&<><div className="execution-metrics"><div><span>无攻击 BER</span><strong data-testid="measured-ber">{fmt(result.metrics.recovery.ber*100,8)}%</strong><small>误码 {result.metrics.recovery.error_bits} / 原始 {result.metrics.recovery.message_bits} bit；擦除 {result.metrics.recovery.erasure_bits} bit 已计入误码</small></div><div><span>字段与预算检查</span><strong>{distortion!.constraints_passed?'通过':'未通过'}</strong><small>其他字段{distortion!.unchanged_other_fields?'保持不变':'发生变化'}；共修改 {distortion!.changed_cells} 个数值单元</small></div></div>
 <div className="table-scroll"><table><thead><tr><th>字段</th><th>最大绝对改变量</th><th>MSE</th><th>修改比例</th><th>单值预算</th></tr></thead><tbody>{distortion!.per_column.map(c=><tr key={c.field}><td>{c.field}</td><td>{fmt(c.max_abs_change,10)}</td><td>{fmt(c.mse,10)}</td><td>{c.changed_ratio==null?'—':fmt(c.changed_ratio*100,6)+'%'}</td><td>{c.permission==='allow'?fmt(c.budget):'禁止修改'}</td></tr>)}</tbody></table></div><p className="execution-note">改变量单位为字段原始单位，MSE 单位为其平方；修改比例的分母为该字段的有限数值单元数。</p>
 {!distortion!.constraints_passed&&<p className="execution-error">{distortion!.violations.map(v=>v.field+'：'+v.code).join('；')}</p>}</>}
 <p className="execution-boundary">本记录仅包含无攻击测量；攻击结果见下方独立报告。NRMSE 和下游任务未评价。</p>
 <div className="execution-downloads">{assessment&&<Button variant="outline" onClick={()=>{location.href=api.assessmentUrl(plan.id,result.id)}}>下载当前约束检查</Button>}<Button variant="outline" onClick={()=>{location.href=api.executionUrl(result.id)}}>下载执行报告</Button>{result.artifacts.map(a=><Button variant="outline" key={a.name} onClick={()=>{location.href=api.artifactUrl(result.id,a.name)}}>{({'watermarked.csv':'下载水印数据','extraction_context.json':'下载提取上下文','extracted_bits.json':'下载提取结果'} as Record<string,string>)[a.name]||a.name}</Button>)}</div>
 <details className="execution-provenance"><summary>执行条件与文件校验</summary><p>消息 SHA-256：{result.condition.message_sha256}</p><p>密钥 SHA-256：{result.condition.key_sha256}</p><p>协议：{result.protocol}；零偏移 QIM / 整数 LSB，逐位嵌入，无额外编码。</p><p>原方案：{result.origin_plan_id}；相同嵌入条件复用测量，当前方案的字段与预算另行检查，不重复嵌入。</p>{result.artifacts.map(a=><p key={a.name}>{a.name} · {a.size_bytes} 字节 · SHA-256 {a.sha256}</p>)}<p>单次总耗时：{fmt(result.timings_seconds.total,4)} 秒；不是重复试验均值。</p></details></div>:<div className="empty-state"><p>该配置尚无执行记录。提交后显示真实测量值。</p></div>}
 </section>
}
