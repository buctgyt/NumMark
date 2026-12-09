import {useState} from 'react'
import {Button} from './components/ui/button'
import {Input} from './components/ui/input'
import type {FieldRule,RegisteredDataset} from './api'

const roleNames={attribute:'普通属性',id:'标识字段',target:'任务目标',time:'时间字段',coordinate:'坐标字段'}
type Action='only_allow'|'allow'|'protect'|'budget'|'role'
export default function FieldConstraintsEditor({dataset,fields,busy,onChange}:{dataset:RegisteredDataset;fields:FieldRule[];busy:boolean;onChange:(fields:FieldRule[])=>void}){
 const [search,setSearch]=useState(''),[filter,setFilter]=useState('all'),[selected,setSelected]=useState<string[]>([])
 const [action,setAction]=useState<Action>('only_allow'),[budget,setBudget]=useState(''),[role,setRole]=useState<FieldRule['role']>('attribute')
 const [error,setError]=useState(''),[notice,setNotice]=useState(''),[undo,setUndo]=useState<{before:FieldRule[];after:string}|null>(null)
 const profile=new Map(dataset.fields.map(f=>[f.name,f]))
 const matches=fields.filter(f=>f.name.toLowerCase().includes(search.toLowerCase())&&(filter==='all'||filter==='numeric'&&profile.get(f.name)?.complete_numeric||filter==='unknown'&&f.permission==='unknown'||filter==='allow'&&f.permission==='allow'||filter==='missing'&&f.permission==='allow'&&f.max_abs_change==null))
 const picked=fields.filter(f=>selected.includes(f.name))
 const hidden=picked.filter(f=>!matches.some(m=>m.name===f.name)).length
 function edit(name:string,patch:Partial<FieldRule>){onChange(fields.map(f=>f.name===name?{...f,...patch}:f));setNotice('');setError('')}
 function apply(){
  setError('');setNotice('');if(!picked.length)return
  if(action==='allow'||action==='only_allow'){
   const invalid=picked.filter(f=>f.role!=='attribute'||!profile.get(f.name)?.complete_numeric)
   if(invalid.length){setError('不能允许修改这些列：'+invalid.map(f=>f.name).join('、')+'。请选择完整数值普通属性；标识、目标、时间和坐标列须保持保护。');return}
  }
  if(action==='budget'){
   if(!budget.trim()||!Number.isFinite(Number(budget))||Number(budget)<0||Number(budget)>1e12){setError('请填写 0 至 1e12 的有限预算值，不能留空。');return}
   if(picked.some(f=>f.permission!=='allow'||f.role!=='attribute'||!profile.get(f.name)?.complete_numeric)){
    setError('批量预算仅用于已允许修改的完整数值普通属性；请调整勾选范围或先设置权限。');return
   }
  }
  const before=structuredClone(fields),after=fields.map(f=>{
   if(!selected.includes(f.name))return action==='only_allow'?{...f,permission:'protect' as const}:f
   if(action==='allow'||action==='only_allow')return {...f,permission:'allow' as const}
   if(action==='protect')return {...f,permission:'protect' as const}
   if(action==='budget')return {...f,max_abs_change:Number(budget)}
   return {...f,role,permission:role==='attribute'?f.permission:'protect' as const}
  })
  setUndo({before,after:JSON.stringify(after)});onChange(after)
  setNotice(action==='only_allow'?`已允许 ${picked.length} 列修改，其余 ${fields.length-picked.length} 列禁止修改。`:
   action==='budget'?`已为 ${picked.length} 列设置预算 ${budget}（各列原始单位）。`:
   action==='role'?`已将 ${picked.length} 列设为${roleNames[role]}${role==='attribute'?'；原权限保持不变':'，并禁止修改'}。`:
   `已将 ${picked.length} 列设为${action==='allow'?'允许':'禁止'}修改，其他列保持不变。`)
 }
 return <section className="panel field-constraints" data-testid="field-constraints"><div className="panel-head"><div><h2>字段约束</h2><p>先勾选字段，再批量设置权限与预算；仍可逐列调整。</p></div><Button variant="outline" disabled={busy} onClick={()=>{const before=structuredClone(fields),after=fields.map(f=>({...f,permission:'protect' as const}));setUndo({before,after:JSON.stringify(after)});onChange(after);setNotice(`已将全部 ${fields.length} 列设为禁止修改。`);setError('')}}>全部设为禁止修改</Button></div>
 <fieldset disabled={busy} className="field-batch-editor"><div className="field-selection-tools"><label>搜索字段<Input aria-label="搜索字段" placeholder="例如 T1、RH_" value={search} onChange={e=>setSearch(e.target.value)}/></label><label>显示范围<select aria-label="字段显示范围" value={filter} onChange={e=>setFilter(e.target.value)}><option value="all">全部字段</option><option value="numeric">完整数值列</option><option value="unknown">权限待确认</option><option value="allow">允许修改</option><option value="missing">允许修改但缺少预算</option></select></label><Button variant="outline" onClick={()=>setSelected(prev=>[...new Set([...prev,...matches.map(f=>f.name)])])} disabled={!matches.length}>勾选当前结果</Button><Button variant="ghost" disabled={!selected.length} onClick={()=>setSelected([])}>清空勾选</Button></div>
 <div className="field-selection-summary" aria-live="polite">显示 {matches.length} / {fields.length} 列；已勾选 <strong>{picked.length}</strong> 列{hidden>0&&<span>（含当前隐藏的 {hidden} 列）</span>}。勾选本身不改变权限。{picked.length>0&&<details><summary>查看勾选字段</summary><p>{picked.map(f=>f.name).join('、')}</p></details>}</div>
 <div className="field-batch-actions"><label>批量操作<select aria-label="字段批量操作" value={action} onChange={e=>{setAction(e.target.value as Action);setError('')}}><option value="only_allow">仅允许勾选列，其余禁止修改</option><option value="allow">允许勾选列修改，其他列不变</option><option value="protect">禁止勾选列修改，其他列不变</option><option value="budget">设置勾选列的改变量预算</option><option value="role">设置勾选列的字段角色</option></select></label>
 {action==='budget'&&<label>单值最大改变量<Input aria-label="批量单值预算" type="number" min="0" max="1000000000000" step="any" placeholder="填写同一预算值" value={budget} onChange={e=>setBudget(e.target.value)}/></label>}
 {action==='role'&&<label>字段角色<select aria-label="批量字段角色" value={role} onChange={e=>setRole(e.target.value as FieldRule['role'])}>{Object.entries(roleNames).map(([v,n])=><option key={v} value={v}>{n}</option>)}</select></label>}
 <Button disabled={!picked.length} onClick={apply}>应用批量设置</Button><Button variant="outline" disabled={!undo||undo.after!==JSON.stringify(fields)} onClick={()=>{if(undo){onChange(undo.before);setUndo(null);setNotice('已撤销上次批量修改。');setError('')}}}>撤销上次批量修改</Button></div>
 {action==='budget'&&<p className="caption">数值按各列原始单位解释。温度、湿度等不同单位的字段应分别勾选、分别设置，不自动使用百分比或标准差换算。</p>}
 {error&&<p className="form-error" role="alert">{error}</p>}{notice&&<p className="field-batch-notice" role="status">{notice}</p>}</fieldset>
 <fieldset disabled={busy} className="table-scroll field-editor field-constraints-table"><table><thead><tr><th>勾选</th><th>字段 / 数据概况</th><th>字段角色</th><th>修改权限</th><th>保持整数</th><th>单值最大改变量</th><th>允许取值范围（可选）</th></tr></thead><tbody>{matches.map(f=>{const stat=profile.get(f.name)!;return <tr key={f.name} className={selected.includes(f.name)?'selected-row':''}><td><input type="checkbox" aria-label={`勾选字段 ${f.name}`} checked={selected.includes(f.name)} onChange={e=>setSelected(q=>e.target.checked?[...q,f.name]:q.filter(n=>n!==f.name))}/></td><td><strong>{f.name}</strong><small>{stat.kind==='integer'?'整数':stat.kind==='numeric'?'数值':stat.kind==='text'?'文本':stat.kind==='empty'?'空列':'混合类型'} · 缺失 {stat.missing} · 非数值 {stat.non_numeric} · 非有限 {stat.nonfinite}</small></td><td><select aria-label={`${f.name} 字段角色`} value={f.role} onChange={e=>edit(f.name,{role:e.target.value as FieldRule['role']})}>{Object.entries(roleNames).map(([v,n])=><option key={v} value={v}>{n}</option>)}</select></td><td><select aria-label={`${f.name} 修改权限`} value={f.permission} onChange={e=>edit(f.name,{permission:e.target.value as FieldRule['permission']})}><option value="unknown">待确认</option><option value="protect">禁止修改</option><option value="allow">允许修改</option></select></td><td><input type="checkbox" aria-label={`${f.name} 保持整数`} checked={f.preserve_integer} onChange={e=>edit(f.name,{preserve_integer:e.target.checked})}/></td><td><Input aria-label={`${f.name} 单值预算`} type="number" min="0" step="any" disabled={f.permission!=='allow'} value={f.max_abs_change??''} placeholder={f.permission==='allow'?'需填写':'—'} onChange={e=>edit(f.name,{max_abs_change:e.target.value.trim()===''?null:Number(e.target.value)})}/></td><td><Input aria-label={`${f.name} 取值下界`} type="number" step="any" value={f.value_min??''} placeholder="下界" onChange={e=>edit(f.name,{value_min:e.target.value.trim()===''?null:Number(e.target.value)})}/><Input aria-label={`${f.name} 取值上界`} type="number" step="any" value={f.value_max??''} placeholder="上界" onChange={e=>edit(f.name,{value_max:e.target.value.trim()===''?null:Number(e.target.value)})}/></td></tr>})}{!matches.length&&<tr><td colSpan={7}>没有符合显示条件的字段；可清空搜索或切换显示范围。</td></tr>}</tbody></table></fieldset><p className="caption">批量操作只修改需求草稿，点击“保存需求并生成候选”后生效。标识、目标、时间和坐标字段须禁止修改。</p>
 </section>
}
