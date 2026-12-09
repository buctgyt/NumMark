import type {AttackPlan, AttackRequirement, ExecutionLink, JointAssessment, JointRow, SavedPlan} from './api'

export type EvidenceState = 'met'|'not_met'|'blocked'|'unsupported'|'not_evaluated'|'failed'|'interrupted'|'running'
export type Verdict = {state:EvidenceState;reason:string;value?:number|null;limit?:number|null}
export type SelectionRow = {id:string;row:JointRow;execution?:ExecutionLink;steps:Verdict[];cumulative:Verdict[]}
export const stateNames:Record<EvidenceState,string> = {met:'满足',not_met:'实测不满足',blocked:'前置排除',unsupported:'接口不支持',not_evaluated:'缺少证据',failed:'执行失败',interrupted:'执行中断',running:'执行中'}
export const attackNames:Record<string,string> = {zero:'置零',delete:'删除',update:'更新',replace:'替换',multifaceted:'混合'}
export const stages = ['字段与预算','无攻击恢复','攻击要求','用途要求']
export const finite = (x:unknown):x is number => typeof x==='number'&&Number.isFinite(x)
export const excluded = (s:EvidenceState) => s==='not_met'||s==='blocked'
export const conditionKey = (r:AttackRequirement) => `${r.attack}:${r.intensity_percent}`
export function combine(values:Verdict[]):Verdict {
 const order:EvidenceState[]=['blocked','not_met','failed','interrupted','unsupported','running','not_evaluated']
 const bad=order.find(s=>values.some(v=>v.state===s))
 return bad?{state:bad,reason:values.filter(v=>v.state!=='met').map(v=>v.reason).join('；')}:{state:'met',reason:values.map(v=>v.reason).join('；')}
}
const statusVerdict=(state:string,reason:string):Verdict=>({state:state in stateNames?state as EvidenceState:'not_evaluated',reason})
export function groupRows(plan:SavedPlan,result:JointAssessment,records:ExecutionLink[]):JointRow[] {
 // Keep candidates that have measurements only in another message/key group as missing here.
 return plan.candidates.map(c=>result.rows.find(r=>r.candidate.id===c.id&&records.some(e=>e.record.id===r.execution_id))
  ||result.rows.find(r=>r.candidate.id===c.id&&!r.execution_id)
  ||{candidate:c,execution_id:null,clean_ber:null,conditions:[],utility:null,status:'not_evaluated',reason:'当前比较组没有测量'})
}
export function analyzeSelection(plan:SavedPlan,result:JointAssessment,records:ExecutionLink[],attackPlan:AttackPlan|undefined,preview?:{rmse:number|null;ber:Record<string,number>}):SelectionRow[] {
 return groupRows(plan,result,records).map(row=>{
  const candidate=row.candidate,execution=records.find(e=>e.record.id===row.execution_id),record=execution?.record
  const preflight:Verdict=candidate.status==='blocked'?{state:'blocked',reason:candidate.checks.filter(c=>c.status!=='pass').map(c=>c.reason).join('；')}
   :candidate.status==='not_integrated'?{state:'unsupported',reason:'方法执行接口尚未接入'}
   :candidate.status==='needs_information'?{state:'not_evaluated',reason:candidate.checks.filter(c=>c.status!=='pass').map(c=>c.reason).join('；')}
   :{state:'met',reason:'字段类型、许可和理论修改预算通过前置检查；不代表已经测得BER'}
  let clean:Verdict
  if(!record)clean={state:'not_evaluated',reason:'当前消息、密钥与执行版本下没有水印测量'}
  else if(record.status!=='completed')clean=statusVerdict(record.status,record.error||'无攻击执行尚未完成')
  else if(!record.metrics||!finite(row.clean_ber))clean={state:'not_evaluated',reason:'缺少完整的无攻击测量'}
  else if(!record.metrics.distortion.constraints_passed||!record.metrics.distortion.unchanged_other_fields||execution?.assessment?.basic_checks_passed===false&&row.clean_ber===0)clean={state:'not_met',reason:'水印数据未通过实际字段或预算检查',value:row.clean_ber,limit:0}
  else clean={state:row.clean_ber===0?'met':'not_met',reason:`无攻击 BER ${(row.clean_ber*100).toFixed(4)}%，要求 0%；擦除计入误码`,value:row.clean_ber,limit:0}
  let protection:Verdict
  if(!attackPlan)protection=plan.spec.protection.attacks.length?{state:'not_evaluated',reason:'需求包含攻击条件，但未选择用于联合筛选的攻击计划'}:{state:'met',reason:'当前没有登记攻击要求；不能解释为通过鲁棒性测试'}
  else protection=combine(attackPlan.requirements.map(q=>{
   const cell=row.conditions.find(c=>conditionKey(c)===conditionKey(q)),limit=preview?.ber[conditionKey(q)]??q.ber_max
   if(!cell)return {state:'not_evaluated',reason:`${attackNames[q.attack]} ${q.intensity_percent}% 缺少当前配置的证据`}
   if(cell.status==='failed'||cell.status==='interrupted'||cell.status==='unsupported'||cell.status==='running')return statusVerdict(cell.status,cell.reason)
   if(!finite(cell.ber))return {state:'not_evaluated',reason:cell.reason||'缺少攻击BER'}
   return {state:cell.ber<=limit?'met':'not_met',reason:`${attackNames[q.attack]} ${q.intensity_percent}%：BER ${(cell.ber*100).toFixed(4)}% / 上限 ${(limit*100).toFixed(4)}%`,value:cell.ber,limit}
  }))
  const utilityChecks:Verdict[]=[],task=result.task,u=row.utility,limit=preview?preview.rmse:result.rmse_increase_max
  if(task.status!=='completed')utilityChecks.push(statusVerdict(task.status,task.error||'用途任务未完成'))
  else if(!task.metrics?.baseline_qualified)utilityChecks.push({state:'not_evaluated',reason:'原始模型未通过基线检查，不能确认用途保持'})
  if(!u)utilityChecks.push({state:'not_evaluated',reason:'缺少当前固定模型下的用途测量'})
  else if(u.status!=='completed')utilityChecks.push(statusVerdict(u.status,u.error||'用途测量未完成'))
  else if(!finite(u.metrics?.rmse_increase))utilityChecks.push({state:'not_evaluated',reason:'缺少RMSE增量'})
  else if(task.status==='completed'&&task.metrics?.baseline_qualified)utilityChecks.push({state:limit==null||u.metrics.rmse_increase<=limit?'met':'not_met',reason:limit==null?'已有用途测量；未设置RMSE增量上限':`RMSE增量 ${u.metrics.rmse_increase.toPrecision(6)} / 上限 ${limit.toPrecision(6)}（目标列单位）`,value:u.metrics.rmse_increase,limit})
  if(plan.spec.utility.nrmse_max!=null)utilityChecks.push({state:'unsupported',reason:'登记了NRMSE要求，但当前接口尚未接入该指标'})
  const steps=[preflight,clean,protection,combine(utilityChecks)]
  return {id:row.execution_id||candidate.id,row,execution,steps,cumulative:steps.map((_,i)=>combine(steps.slice(0,i+1)))}
 })
}
export function countStates(rows:SelectionRow[],stage:number){
 return {met:rows.filter(r=>r.cumulative[stage].state==='met').length,excluded:rows.filter(r=>excluded(r.cumulative[stage].state)).length,unresolved:rows.filter(r=>r.cumulative[stage].state!=='met'&&!excluded(r.cumulative[stage].state)).length}
}
