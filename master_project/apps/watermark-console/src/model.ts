export type Status = 'pass' | 'fail' | 'missing' | 'unsupported'
export type Attack = {id:string;attack:string;attackLabel:string;intensity:number;ber:number|null;berMin:number|null;berMax:number|null;valid:number;count:number;errors:number;source:string;unit:string}
export type Science = {metric:string;mean:number;minimum:number;maximum:number;unit:string;n:number;path:string}
export type Candidate = {id:string;configId:string;method:string;parameterText:string;parameter:number|null;cleanBer:number|null;cleanPass:boolean;nrmse:number|null;taskMetric:string;taskDelta:number|null;taskStatus:string;science:Science[];conditions:Attack[];coverage:Record<string,{status:string;reason:string}>}
export type Dataset = {id:string;name:string;domain:string;group:string;shape:number[];hash:string;messageBits:number;originalRequired:boolean;fields:string[];scoring:Record<string,unknown>;exportProtocol:string;candidates:Candidate[];outsideGroup:{method:string;shape:string;messageBits:string;group:string}[]}
export type Evidence = {schemaVersion:number;kind:string;protocol:string;note:string;sources:{path:string;sha256:string}[];datasets:Dataset[]}
export type Requirements = {attack:string;intensity:number;ber:string;nrmse:string;science:string;scienceLimit:string;taskLimit:string;task:string;messageBits:string}
export type Check = {label:string;status:Status;reason:string;value?:number|null;limit?:number|null;unit?:string}
export type Decision = {candidate:Candidate;status:Status;checks:Check[];condition:Attack|undefined}
export const attacks = [{id:'update',name:'更新'},{id:'replace',name:'替换'},{id:'zero',name:'置零'},{id:'delete',name:'删除'},{id:'multifaceted',name:'混合'}]
export const statusNames:Record<Status,string> = {pass:'满足要求',fail:'指标超限',missing:'证据不足',unsupported:'接口不支持'}
export function fmt(n:number|null|undefined, digits=4) { if(n==null||!Number.isFinite(n))return '—'; if(n===0)return '0'; if(Math.abs(n)<0.0001)return n.toExponential(2); return Number(n.toFixed(digits)).toString() }
export function defaults(d:Dataset):Requirements {return {attack:'update',intensity:50,ber:'1',nrmse:'0.002',science:d.candidates[0].science[0]?.metric||'',scienceLimit:d.name==='OISST'?'0.5':d.name==='ERA5'?'0.05':'99',taskLimit:'',task:'message',messageBits:String(d.messageBits)}}
export function scienceInfo(s:Science|undefined){return {factor:s?.unit==='比例'?100:1,unit:s?.unit==='比例'?'%':s?.unit||'',high:!!s&&/重合|相关/.test(s.metric)}}
export function taskLabel(c:Candidate){return c.taskMetric==='macro_f1_drop_pp'?'Macro-F1 下降（百分点）':'任务 RMSE 相对增幅（%）'}
export function errors(r:Requirements){const out:string[]=[]; for(const [name,value,required,max] of [['BER 上限',r.ber,true,100],['NRMSE 上限',r.nrmse,false,Infinity],['用途指标阈值',r.scienceLimit,false,Infinity],['任务损失上限',r.taskLimit,false,Infinity],['消息位数',r.messageBits,true,Infinity]] as const){if(value.trim()===''&&!required)continue;if(value.trim()===''||!Number.isFinite(Number(value))||Number(value)<0||Number(value)>max)out.push(name+'格式无效');}if(!Number.isInteger(Number(r.messageBits))||Number(r.messageBits)<1)out.push('消息位数须为正整数');return [...new Set(out)]}
export function evaluate(c:Candidate,r:Requirements,scopeValid:boolean):Decision {
 const a=c.conditions.find(a=>a.attack===r.attack&&a.intensity===r.intensity);const checks:Check[]=[]
 if(!scopeValid||r.task!=='message'||Number(r.messageBits)!==64||errors(r).length){checks.push({label:'比较条件',status:'missing',reason:errors(r).join('；')||'输入、字段约束或保护任务与历史记录不同，需要重新评价。'});return {candidate:c,status:'missing',checks,condition:undefined}}
 checks.push({label:'无攻击恢复',status:c.cleanBer==null?'missing':c.cleanPass&&c.cleanBer===0?'pass':'fail',reason:c.cleanBer==null?'缺少无攻击 BER':`历史最大 BER ${fmt(c.cleanBer*100)}%`,value:c.cleanBer==null?null:c.cleanBer*100,limit:0,unit:'%'})
 function threshold(label:string,value:number|null,limitText:string,unit:string,high=false){if(limitText.trim()==='')return;const limit=Number(limitText); const status:Status=value==null?'missing':(high?value>=limit:value<=limit)?'pass':'fail';checks.push({label,status,value,limit,unit,reason:value==null?'缺少该指标的同条件结果':`${fmt(value,6)}${unit} ${high?'≥':'≤'} ${fmt(limit,6)}${unit}${status==='fail'?'，不满足':'，满足'}`})}
 if(!a){const cv=c.coverage[r.attack];checks.push({label:'攻击后恢复',status:cv?.status==='不支持'?'unsupported':'missing',reason:cv?.status==='不支持'?cv.reason:'缺少该攻击类型和强度的结果'})}else if(a.errors>0||a.valid!==a.count||a.ber==null){checks.push({label:'攻击后恢复',status:'missing',reason:`记录不完整或存在解码异常（有效 ${a.valid}/${a.count}），不能据均值判定通过。`})}else threshold('攻击后平均 BER',a.ber*100,r.ber,'%')
 threshold('总 NRMSE',c.nrmse,r.nrmse,'')
 const s=c.science.find(s=>s.metric===r.science);const info=scienceInfo(s)
 if(r.science)threshold(r.science,s?s.mean*info.factor:null,r.scienceLimit,info.unit,info.high)
 if(r.taskLimit)threshold(taskLabel(c),c.taskDelta,r.taskLimit,'')
 const status:Status=checks.some(c=>c.status==='fail')?'fail':checks.some(c=>c.status==='unsupported')?'unsupported':checks.some(c=>c.status==='missing')?'missing':'pass'
 return {candidate:c,status,checks,condition:a}
}
export function groupStatus(ds:Decision[]):Status{return ds.some(d=>d.status==='pass')?'pass':ds.some(d=>d.status==='missing')?'missing':ds.every(d=>d.status==='unsupported')?'unsupported':'fail'}
export function saveJSON(name:string,value:unknown){const u=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)+'\n'],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)}
