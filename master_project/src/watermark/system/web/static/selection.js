/* Pure presentation of server-validated, frozen-evidence decisions. */
const selectionState={catalog:null,current:null,source:{kind:'benchmark'},result:null,id:null,sequence:0,loading:false};
const selectionLabels={retained:'符合当前要求',excluded:'超出当前要求',insufficient:'证据不足'};
const selectionCheckLabels={pass:'通过',fail:'超限',unknown:'缺证据'};
function selectionApi(path,options={}){return api(path,options.body===undefined?options:{...options,headers:{'Content-Type':'application/json'},body:JSON.stringify(options.body)});}
function selectionError(message=''){const el=$('#selection-error');el.textContent=message;el.hidden=!message;}
function selectionOptions(values){return values.map(([value,label])=>`<option value="${escapeHTML(value)}">${escapeHTML(label)}</option>`).join('');}
function selectionDataset(){return selectionState.current?.datasets.find(d=>d.id===$('#selection-dataset').value);}
function selectionReset(){selectionState.result=null;selectionState.id=null;$('#selection-status').value='all';$('#selection-result').hidden=true;$('#selection-empty').hidden=false;selectionError();}
function selectionBusy(busy){selectionState.loading=busy;$('#selection-form').querySelectorAll('input,select,button').forEach(e=>e.disabled=busy);$('#selection-save').disabled=busy;}
function selectionFillDataset(request){
  const d=selectionDataset();if(!d)return;
  $('#selection-group').innerHTML=selectionOptions([['','全部组 · 仅按绝对要求筛选'],...d.group_details.map(g=>[g.id,`输入 ${g.input_rows.join('/')} 行 · ${g.message_bits.join('/')} bit · ${g.count} 个配置 (${g.id.slice(0,8)})`])]);
  $('#selection-fields').innerHTML=selectionOptions(d.fields.map(f=>[f,f]));
  $('#selection-constraints').innerHTML='';$('#selection-summary').value='mean';$('#selection-original').value='yes';$('#selection-bits').value='0';
  if(request){$('#selection-group').value=request.group||'';$('#selection-summary').value=request.summary_mode||'mean';$('#selection-original').value=request.original_available===false?'no':'yes';$('#selection-bits').value=request.minimum_message_bits||0;
    [...$('#selection-fields').options].forEach(o=>o.selected=(request.protected_fields||[]).includes(o.value));
    for(const c of request.constraints||[])selectionAddConstraint(c);
  }
  selectionReset();
}
function selectionAddConstraint(c){
  const d=selectionDataset();if(!d)return;
  const used=new Set([...document.querySelectorAll('.selection-metric')].map(e=>e.value));
  const key=c?.metric||Object.keys(d.metrics).find(k=>!used.has(k));if(!key)return;
  const row=document.createElement('div');row.className='selection-constraint';
  row.innerHTML=`<div class="field"><label>指标<select class="selection-metric">${selectionOptions(Object.entries(d.metrics).map(([k,m])=>[k,`${m.label} (${m.unit})`]))}</select></label></div><div class="field"><label>上限 ≤<input class="selection-limit" type="number" min="0" step="any" required value="0"></label></div><button class="text-button selection-remove" type="button" aria-label="移除此指标">移除</button>`;
  row.querySelector('select').value=key;row.querySelector('input').value=c?.limit??0;
  row.querySelector('button').onclick=()=>{row.remove();selectionReset();};
  $('#selection-constraints').append(row);
}
async function selectionLoadSource(source,request){
  const token=++selectionState.sequence;selectionBusy(true);selectionReset();
  try{
    const data=source.kind==='benchmark'?selectionState.catalog.benchmark:await selectionApi('/api/selection/source',{method:'POST',body:source});
    if(token!==selectionState.sequence)return;
    selectionState.source=source;selectionState.current=data;
    if(source.kind==='selection'&&![...$('#selection-source').options].some(o=>o.value==='saved:'+source.id))$('#selection-source').add(new Option('保存快照 · '+source.id.slice(0,8),'saved:'+source.id));
    $('#selection-source').value=source.kind==='benchmark'?'benchmark':source.kind==='selection'?'saved:'+source.id:source.id;
    $('#selection-dataset').innerHTML=selectionOptions(data.datasets.map(d=>[d.id,`${d.name} · ${d.count} 个配置`]));
    if(request)$('#selection-dataset').value=request.dataset;
    $('#selection-source-note').textContent=source.kind==='selection'?'复用这次选择保存的证据快照；编辑要求会创建新记录，不改变旧选择。':source.kind==='benchmark'?'研究快照：22 个数据集、529 个已验证可恢复配置。在线嵌入目前为 QIM、LSB。':'使用此批次固定模型、评分记录和配对扰动；未完成的重复不会按成功计算。';
    selectionFillDataset(request);
  }catch(e){if(token===selectionState.sequence){selectionState.current=null;selectionState.source=null;selectionError(e.message);}}
  finally{if(token===selectionState.sequence){selectionBusy(false);$('#selection-run').disabled=!selectionState.current;}}
}
function selectionPayload(){return {source:selectionState.source,request:{dataset:$('#selection-dataset').value,group:$('#selection-group').value,
  summary_mode:$('#selection-summary').value,protected_fields:[...$('#selection-fields').selectedOptions].map(o=>o.value),original_available:$('#selection-original').value==='yes',minimum_message_bits:Number($('#selection-bits').value),
  constraints:[...document.querySelectorAll('.selection-constraint')].map(row=>({metric:row.querySelector('select').value,limit:Number(row.querySelector('input').value)}))}};}
function selectionFormat(v){return typeof v==='number'?v===0?'0':Number(v.toPrecision(7)).toString():'—';}
function selectionRenderCandidates(){
  const d=selectionState.result;if(!d)return;const status=$('#selection-status').value;
  const rows=d.results.filter(r=>status==='all'||r.status===status);
  $('#selection-candidates').innerHTML=rows.length?rows.map(r=>{
    const c=r.candidate;const failures=r.checks.filter(x=>x.status!=='pass');
    const reason=failures.length?failures.map(x=>`${x.label}：${x.reason}`).join('；'):d.constrained?'已设置的要求均有证据且通过；其他用途尚未判断。':'未设置用途限制；保留不表示已证明适合所有用途。';
    const scope=Object.entries(c.scope_counts||{}).map(([s,vs])=>`${{full:'全体',input:'输入及依赖',modified:'被修改'}[s]||s}：${vs.map(selectionFormat).join(' / ')}`).join('；');
    const dependency=c.dependency?`<p><b>用途依赖：</b>${escapeHTML(c.dependency.definition_id)}，读取 ${c.dependency.required_fields.length} 个字段。${c.dependency.unchanged_by_untouched_inputs?'该用途对照输出不变与水印步骤未修改所读字段一致，不能推断其他用途也不受影响。':c.dependency.relevant_fields_modified?'水印步骤改动了至少一个用途依赖字段。':'用途对照中的所读字段未被水印步骤修改。'}</p><details><summary>查看用途依赖字段</summary><p class="selection-wrap">${escapeHTML(c.dependency.required_fields.join('、'))}</p></details>`:'';
    return `<article class="card selection-candidate" data-state="${r.status}"><div class="card-heading"><h3>${escapeHTML(c.method)}</h3><span class="selection-badge ${r.status}">${selectionLabels[r.status]}</span></div><p>${escapeHTML(c.parameter_summary||'参数见依据')}</p><p class="selection-reason">${escapeHTML(reason)}</p><p class="muted-note">输入 ${c.input_rows.toLocaleString()} 行 · 消息 ${c.message_bits} bit · 比较组 ${escapeHTML(c.group)}</p><details><summary>查看逐项依据与参数</summary>
      <div class="table-scroll"><table class="selection-table"><thead><tr><th>要求</th><th>判断</th><th>观测值 / 上限</th><th>重复与范围</th></tr></thead><tbody>${r.checks.map(x=>{const m=x.evidence;return `<tr><td>${escapeHTML(x.label)}</td><td>${selectionCheckLabels[x.status]}</td><td>${x.value!=null?`${selectionFormat(x.value)} / ${selectionFormat(x.limit)} ${escapeHTML(x.unit||'')}`:escapeHTML(x.reason)}</td><td>${m?`${m.n}/${m.expected} · [${selectionFormat(m.min)}, ${selectionFormat(m.max)}]`:''}</td></tr>`;}).join('')}</tbody></table></div>
      <p class="muted-note">评分记录数（逐次）：${escapeHTML(scope||'未记录')}。不同配置的被修改记录可能不同。</p>${dependency}
      <p class="selection-wrap"><b>完整流程实际修改字段：</b>${escapeHTML(c.modified_fields.join('、')||'未观测到或未记录；见字段证据完整性')}</p>
      <details><summary>完整配置与来源</summary><pre class="selection-json">${escapeHTML(JSON.stringify({parameters:c.parameters,input_sha256:c.input_sha256,source:c.evidence,fields_complete:c.fields_complete,field_protection_reference:c.field_protection_reference,watermark_modified_fields:c.watermark_modified_fields},null,2))}</pre></details>
      </details></article>`;
  }).join(''):'<div class="card"><p>当前状态下没有候选。</p></div>';
}
function selectionRender(decision,id){
  selectionState.result=decision;selectionState.id=id||null;$('#selection-empty').hidden=true;$('#selection-result').hidden=false;
  $('#selection-counts').innerHTML=Object.entries(decision.counts).map(([k,v])=>`<div><strong>${v}</strong><span>${selectionLabels[k]}</span></div>`).join('');
  $('#selection-result-note').textContent=`${decision.candidate_count} 个配置 · ${decision.group_count} 个严格比较组。${decision.constrained?'仅对当前已设置要求判断。':'未设置用途限制。'} ${decision.request.summary_mode==='observed_max'?'采用已有重复最大值。':'采用重复均值，成本取中位数。'}`;
  $('#selection-notes').innerHTML=decision.notes.map(n=>`<p>${escapeHTML(n)}</p>`).join('');
  $('#selection-save').hidden=!!id;$('#selection-saved').hidden=!id;
  if(id)$('#selection-saved').innerHTML=`<p>选择已保存 · <code>${escapeHTML(id)}</code></p><div class="selection-links">${['comparison.csv','decision.json','evidence.json'].map(f=>`<a href="/api/selections/${id}/files/${f}" download>${escapeHTML(f)} ↓</a>`).join('')}<button id="selection-replay" type="button" class="text-button">复算本次选择</button></div><p id="selection-replay-status" role="status"></p>`;
  if(id)$('#selection-replay').onclick=async()=>{const b=$('#selection-replay');b.disabled=true;try{const r=await selectionApi(`/api/selections/${id}/replay`,{method:'POST',body:{}});$('#selection-replay-status').textContent=r.status==='verified'?'复算通过：保存的证据、规则与全部判断一致。':'检测到规则或判断变化，请查看导出记录。';}catch(e){selectionError(e.message);}finally{b.disabled=false;}};
  selectionRenderCandidates();
}
async function selectionRefreshHistory(){const rows=await selectionApi('/api/selections');$('#selection-history').innerHTML=rows.length?rows.map(r=>`<p><a href="#selection/${r.id}">${escapeHTML(r.dataset)} · ${escapeHTML(new Date(r.created_at).toLocaleString())}</a> · 保留 ${r.counts.retained} / 超限 ${r.counts.excluded} / 缺证据 ${r.counts.insufficient}</p>`).join(''):'<p>还没有保存的选择记录。</p>';}
async function openSelection(id,requestNumber){
  selectionError();
  if(!selectionState.catalog){selectionState.catalog=await selectionApi('/api/selection/catalog');
    $('#selection-source').innerHTML=selectionOptions([['benchmark','研究配置快照'],...selectionState.catalog.batches.map(b=>[b.id,`重复批次 · ${b.name} · ${b.id.slice(0,8)}`])]);
    $('#selection-presets').innerHTML=selectionState.catalog.presets.map((p,i)=>`<button type="button" class="text-button" data-selection-preset="${i}">${escapeHTML(p.label)}</button>`).join('');
    $('#selection-presets').onclick=async e=>{const b=e.target.closest('[data-selection-preset]');if(!b)return;await selectionLoadSource({kind:'benchmark'},selectionState.catalog.presets[Number(b.dataset.selectionPreset)].request);};
    const study=await selectionApi('/api/selection/research-files/cases.json');
    $('#selection-case-table').innerHTML='<div class="table-scroll"><table class="selection-table"><thead><tr><th>案例与要求</th><th>符合</th><th>超限</th><th>缺证据</th><th>变化依据</th></tr></thead><tbody>'+study.cases.map((c,i)=>`<tr><td><button class="text-button" type="button" data-case="${i}">${escapeHTML(c.case+' · '+c.step)}</button></td><td>${c.counts.retained}</td><td>${c.counts.excluded}</td><td>${c.counts.insufficient}</td><td>${c.transitions.length?`<details><summary>${c.transitions.length} 项状态变化</summary>${c.transitions.map(t=>`<p>${escapeHTML(t.configuration_id)}：${escapeHTML(t.before)} → ${escapeHTML(t.after)}<br>${escapeHTML(t.reasons.map(x=>x.label+'：'+x.reason).join('；'))}</p>`).join('')}</details>`:'候选状态未改变'}</td></tr>`).join('')+'</tbody></table></div>';
    $('#selection-case-table').onclick=async e=>{const b=e.target.closest('[data-case]');if(b)await selectionLoadSource({kind:'benchmark'},study.cases[Number(b.dataset.case)].request);};
  }
  if(requestNumber!==state.routeRequest)return;
  const sources=await selectionApi('/api/selection/catalog');
  for(const b of sources.batches)if(![...$('#selection-source').options].some(o=>o.value===b.id))$('#selection-source').add(new Option('重复批次 · '+b.name+' · '+b.id.slice(0,8),b.id));
  await selectionRefreshHistory();
  if(id?.startsWith('batch-')){await selectionLoadSource({kind:'batch',id:id.slice(6)});}
  else if(id){const saved=await selectionApi(`/api/selections/${encodeURIComponent(id)}`);if(requestNumber!==state.routeRequest)return;
    const source={kind:'selection',id};
    await selectionLoadSource(source,saved.decision.request);selectionRender(saved.decision,id);
  }else if(!selectionState.current)await selectionLoadSource({kind:'benchmark'});
}
function initializeSelection(){
  $('#selection-source').onchange=()=>selectionLoadSource($('#selection-source').value==='benchmark'?{kind:'benchmark'}:$('#selection-source').value.startsWith('saved:')?{kind:'selection',id:$('#selection-source').value.slice(6)}:{kind:'batch',id:$('#selection-source').value});
  $('#selection-dataset').onchange=()=>selectionFillDataset();
  $('#selection-add').onclick=()=>{selectionAddConstraint();selectionReset();};
  $('#selection-form').addEventListener('input',selectionReset);
  $('#selection-form').addEventListener('change',e=>{if(!['selection-source','selection-dataset'].includes(e.target.id))selectionReset();});
  $('#selection-status').onchange=selectionRenderCandidates;
  $('#selection-form').onsubmit=async e=>{e.preventDefault();selectionError();selectionBusy(true);const token=selectionState.sequence;try{const result=await selectionApi('/api/selection/preview',{method:'POST',body:selectionPayload()});if(token===selectionState.sequence)selectionRender(result);}catch(e){selectionError(e.message);}finally{selectionBusy(false);}};
  $('#selection-save').onclick=async()=>{selectionBusy(true);selectionError();try{const saved=await selectionApi('/api/selections',{method:'POST',body:selectionPayload()});selectionRender(saved.decision,saved.id);await selectionRefreshHistory();history.replaceState(null,'',`#selection/${saved.id}`);}catch(e){selectionError(e.message);}finally{selectionBusy(false);}};
}
