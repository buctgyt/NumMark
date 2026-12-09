"use strict";
const purposeUI={dataset:null,preview:null,report:null,timer:null,busy:false,load:0,caseNotes:{}};
const purposeNames={retained:'符合要求',excluded:'超出要求',insufficient:'证据不足',queued:'等待执行',running:'执行中',completed:'已完成',partial:'部分失败',failed:'执行失败',interrupted:'已中断'};
const purposePhases={train:'训练',selection:'参数筛选',confirmation:'独立验收'};
const purposeStage={queued:'等待执行',training:'干净数据训练',selection:'参数筛选',confirmation:'独立验收',finished:'完成',failed:'执行失败',interrupted:'已中断'};
function pEl(name){return $(`#purpose-${name}`);}
function pVal(name){return pEl(name).value;}
function pError(message){pEl('error').textContent=message||'';pEl('error').hidden=!message;}
function pInvalid(){purposeUI.preview=null;pEl('start').disabled=true;pEl('preview-result').textContent='';}
function pSetBusy(value){purposeUI.busy=value;pEl('preview').disabled=value;pEl('start').disabled=value||!purposeUI.preview;pEl('upload').disabled=value;document.querySelectorAll('[data-purpose-example]').forEach(b=>b.disabled=value);}
function pOptions(names,selected){return names.map(n=>`<option value="${escapeHTML(n)}"${selected?.includes(n)?' selected':''}>${escapeHTML(n)}</option>`).join('');}
function pSelected(name){return Array.from(pEl(name).selectedOptions,o=>o.value);}
function pList(name){const v=pVal(name).trim();if(!v)return [];const nums=v.split(',').map(x=>Number(x.trim()));if(nums.some(x=>!Number.isFinite(x))||v.split(',').some(x=>!x.trim()))throw new Error('参数请使用逗号分隔的有限数字。');return nums;}
function pBadge(status){return `<span class="purpose-badge ${['retained','excluded','insufficient'].includes(status)?status:''}">${escapeHTML(purposeNames[status]||status)}</span>`;}
function pLink(id,file,label){return `<a href="/api/purpose/${id}/files/${file}" download>${escapeHTML(label)} ↓</a>`;}
function stopPurposePolling(){clearTimeout(purposeUI.timer);purposeUI.timer=null;}
function pTaskMetrics(){
  const regression=pVal('task')==='numeric_ridge_regression';
  const metrics=regression?[['rmse','RMSE'],['mae','MAE'],['r2','R²']]:[['macro_f1','Macro-F1'],['accuracy','Accuracy'],['auroc','AUROC（仅二分类）']];
  pEl('metric').innerHTML=metrics.map(([id,name])=>`<option value="${id}">${name}</option>`).join('');pEl('task-limit').value=regression?.1:1;pMetricUnit();
}
function pMetricUnit(){pEl('unit').textContent=pVal('metric')==='r2'?'（无量纲）':pVal('task')==='numeric_ridge_regression'?'（目标字段单位）':'（百分点）';}
function pRefreshFeatures(preset){
  if(!purposeUI.dataset)return;
  const info=purposeUI.dataset,features=info.fields.filter(f=>['integer','number'].includes(f.kind)&&!f.missing&&!f.nonfinite&&![pVal('label'),pVal('id')].includes(f.name)).map(f=>f.name);
  pEl('features').innerHTML=pOptions(features,preset?.features||features);
  const carriers=info.fields.filter(f=>features.includes(f.name)&&!f.binary).map(f=>f.name);const old=pVal('column');
  pEl('column').innerHTML=pOptions(carriers);if(carriers.includes(old))pEl('column').value=old;
  pEl('protected').innerHTML=pOptions(info.columns.filter(c=>![pVal('column'),pVal('label'),pVal('id')].includes(c)));
  pCarrier();
}
function pCarrier(){if(purposeUI.dataset){const kept=pSelected('protected');pEl('protected').innerHTML=pOptions(purposeUI.dataset.columns.filter(n=>![pVal('column'),pVal('label'),pVal('id')].includes(n)),kept);}const f=purposeUI.dataset?.fields.find(f=>f.name===pVal('column'));pEl('integer').value=f?.kind==='integer'?'yes':'no';if(f?.kind!=='integer')pEl('lsb').value='no';}
async function pLoadData(id,preset){
  if(!id)return;const token=++purposeUI.load,info=await api(`/api/datasets/${id}`);if(token!==purposeUI.load)return;
  if(info.status!=='ready')throw new Error(info.error||'数据尚未导入完成');purposeUI.dataset=info;pInvalid();
  pEl('label').innerHTML=pOptions(info.columns);pEl('label').value=preset?.configuration.label_column||info.columns.at(-1);
  pEl('id').innerHTML='<option value="">不使用实体 ID</option>'+pOptions(info.columns);
  pEl('id').value=preset?.configuration.id_column||(['id','row_id'].find(n=>info.columns.includes(n))||'');
  if(preset)pEl('task').value=preset.configuration.task.id;
  pTaskMetrics();pRefreshFeatures(preset?.configuration.task);
  pEl('data-note').textContent=`${info.filename} · ${info.rows.toLocaleString()} 行，${info.columns.length} 列。请确认目标、特征与实体 ID 的用途。`;
  if(preset){
    const c=preset.configuration,u=preset.purpose,r=preset.research;
    for(const [k,v] of Object.entries({column:c.column,message:c.message,repetition:c.repetition,integer:c.preserve_integer?'yes':'no',bounds:c.bounds.map(x=>x??'').join(','),title:u.title,rationale:u.rationale,metric:u.task_metric,'task-limit':u.task_limit,'ber-limit':u.ber_limit,'dist-limit':u.distortion_limit,summary:u.summary_mode,strengths:preset.parameters.filter(p=>p.method==='QIM').map(p=>p.strength).join(','),lsb:preset.parameters.some(p=>p.method==='LSB')?'yes':'no',repeats:r.repeats,seed:r.seed,noise:r.noise.join(','),rounding:r.rounding.join(',')}))pEl(k).value=v;
    pEl('protected').innerHTML=pOptions(info.columns.filter(n=>![c.column,c.label_column,c.id_column].includes(n)),c.protected_columns);pMetricUnit();
  }
}
async function pDatasets(preferred,preset,reload=true){
  const datasets=(await api('/api/datasets')).filter(d=>d.status==='ready'&&d.kind==='generic-csv-v1');
  const selected=preferred||pVal('dataset')||datasets[0]?.id||'';
  pEl('dataset').innerHTML='<option value="">请选择数据或导入新示例</option>'+datasets.map(d=>`<option value="${d.id}">${escapeHTML(d.filename)} · ${d.rows.toLocaleString()} 行</option>`).join('');
  pEl('dataset').value=selected;if(pVal('dataset')&&reload)await pLoadData(selected,preset);
}
async function pWaitImport(info){
  while(['queued','importing','parsing'].includes(info.status)){
    pEl('import-status').textContent=`正在导入 ${info.filename}…`;
    await new Promise(resolve=>setTimeout(resolve,600));info=await api(`/api/datasets/${info.id}`);
  }
  if(info.status!=='ready')throw new Error(info.error||'数据导入失败');return info;
}
function pRequest(){
  const bounds=pVal('bounds').split(',').map(v=>v.trim()?Number(v):null);
  if(bounds.length!==2||bounds.some(v=>v!==null&&!Number.isFinite(v)))throw new Error('上下界须用一个逗号分隔，留空表示不限。');
  const label=pVal('label'),id=pVal('id'),seed=Number(pVal('seed'));
  return {configuration:{dataset_id:pVal('dataset'),column:pVal('column'),message:pVal('message'),repetition:Number(pVal('repetition')),
    task:{id:pVal('task'),label,features:pSelected('features'),seed,test_fraction:.2},label_column:label,id_column:id,
    protected_columns:[...new Set([...pSelected('protected'),label,id].filter(Boolean))],preserve_integer:pVal('integer')==='yes',bounds},
    parameters:[...pList('strengths').map(strength=>({method:'QIM',strength})),...(pVal('lsb')==='yes'?[{method:'LSB',strength:1}]:[])],
    research:{repeats:Number(pVal('repeats')),seed,noise:pList('noise'),rounding:pList('rounding')},
    purpose:{title:pVal('title'),rationale:pVal('rationale'),task_metric:pVal('metric'),task_limit:Number(pVal('task-limit')),ber_limit:Number(pVal('ber-limit')),distortion_limit:Number(pVal('dist-limit')),summary_mode:pVal('summary')}};
}
async function openPurpose(id,request){
  pError('');pEl('builder').hidden=!!id;pEl('output').hidden=!id;
  if(id){pEl('output').innerHTML='<section class="card"><p>正在读取用途实验…</p></section>';if(!/^[a-f0-9]{32}$/.test(id))throw new Error('用途实验编号无效');await pPoll(id,request);return;}
  const catalog=await api('/api/purpose/catalog');if(request!==state.routeRequest)return;
  pEl('examples').innerHTML=catalog.examples.map(e=>`<button type="button" class="button secondary" data-purpose-example="${e.id}">使用 ${escapeHTML(e.name)}</button>`).join('')+'<p class="muted-note">'+catalog.examples.map(e=>`${escapeHTML(e.name)}：${escapeHTML(e.transform)}`).join('<br>')+'</p>';
  await pDatasets(undefined,undefined,!purposeUI.dataset);
  const rows=await api('/api/purpose');if(request!==state.routeRequest)return;
  pEl('history').innerHTML=rows.length?`<div class="table-scroll"><table><thead><tr><th>用途</th><th>数据</th><th>状态</th><th>创建时间</th></tr></thead><tbody>${rows.map(r=>`<tr><td><a href="#purpose/${r.id}">${escapeHTML(r.title)}</a></td><td>${escapeHTML(r.dataset_name)}</td><td>${pBadge(r.status)}</td><td>${clock(r.created_at)}</td></tr>`).join('')}</tbody></table></div>`:'<p class="muted-note">尚无用途实验。先填写要求，再预检并固定方案。</p>';
}
async function pPoll(id,request){
  const job=await api(`/api/purpose/${id}`);if(request!==state.routeRequest)return;
  pEl('output').innerHTML=`<section class="card"><h2>${escapeHTML(job.title)}</h2><p>${escapeHTML(purposeStage[job.stage]||job.stage)} · ${job.progress}% · ${job.evaluations} 次计划评价</p><progress value="${job.progress}" max="100"></progress><div class="purpose-stage">${['training','selection','confirmation','finished'].map(k=>`<span class="${job.stage===k?'current':''}">${purposeStage[k]}</span>`).join('')}</div><p class="muted-note">筛选结束后固定名单，再自动执行独立验收；执行失败也保留。</p>${job.error?`<p class="notice error">${escapeHTML(job.error)}</p>`:''}${pLink(id,'plan.json','已固定的完整方案')}</section>`;
  if(['queued','running'].includes(job.status)){purposeUI.timer=setTimeout(()=>pPoll(id,request).catch(e=>pError(e.message)),1000);return;}
  if(['completed','partial'].includes(job.status)){const report=await api(`/api/purpose/${id}/report`);if(request!==state.routeRequest)return;purposeUI.report=report;purposeUI.caseNotes=await api('/purpose-cases.json').catch(()=>({}));if(request!==state.routeRequest)return;pRenderReport(report);}
}
function pRenderReport(r){
  const p=r.plan,u=p.purpose,unit=u.task_metric_schema.unit==='fraction'?'百分点':u.task_metric_schema.unit==='target_units'?'目标单位':'无量纲';
  const rows=r.decisions.selection.purpose.results,confirm=r.decisions.confirmation.purpose.results;
  const complete=Object.values(r.trials).flat().flatMap(t=>t.conditions).filter(c=>c.status==='completed').length;
  pEl('output').innerHTML=`<section class="card"><div class="card-heading"><h2>${escapeHTML(u.title)}</h2>${pBadge(r.status)}</div>
    ${purposeUI.caseNotes[r.id]?`<div class="notice info">${escapeHTML(purposeUI.caseNotes[r.id].text)}</div>`:''}<p>${escapeHTML(p.dataset.filename)} · 模型仅训练一次 · ${complete} / ${p.estimate.evaluations} 次评价完成</p>
    <div class="metric-pairs">${Object.entries(p.split.row_counts).map(([k,v])=>`<div>${purposePhases[k]}<b>${v.toLocaleString()}</b>行</div>`).join('')}<div>分区重叠<b>0</b>特征／实体组</div></div>
    <p>固定要求：无扰动 BER = 0；扰动 BER ≤ ${number(u.ber_limit)}；配对数据 RMSE ≤ ${number(u.distortion_limit)}；配对 ${escapeHTML(u.task_metric_schema.name)} 损失 ≤ ${number(u.task_limit)} ${unit}。采用${u.summary_mode==='mean'?'重复均值':'观测最大值'}。</p>
    <p class="muted-note">嵌入字段：${escapeHTML(p.configuration.column)}；${p.configuration.preserve_integer?'保持整数':'浮点数'}；下界 ${p.configuration.bounds[0]??'未设置'}，上界 ${p.configuration.bounds[1]??'未设置'}。</p>
    <p class="muted-note">依据：${escapeHTML(u.rationale)}</p>
    <details><summary>方案、冻结记录与复核</summary><p class="muted-note">先保存方案 → 筛选完成后固定名单 → 独立验收全部候选。后续修改要求需创建新实验；已查看的验收数据不能继续视为未见数据。</p><div class="selection-links">${['plan.json','selection_lock.json','report.json','comparison.csv','trials.csv','partitions.csv','manifest.json','verification.json'].map(f=>pLink(r.id,f,f)).join('')}</div><p><button class="button secondary" type="button" id="purpose-verify">核对产物与冻结名单</button> <span id="purpose-verify-result"></span></p><p class="muted-note">此按钮核对哈希、分区与决策复算；深度提取／预测复算通过服务器验收脚本执行。</p></details></section>
    <section class="card"><h2>选择策略在独立数据上的表现</h2><p>三种策略的筛选名单先固定，再统一按完整用途要求验收。比例的分母是配置数，不是统计置信度。</p><div class="table-scroll"><table><thead><tr><th>筛选策略</th><th>留下的参数编号</th><th>符合用途 / 入选数</th><th>超限 / 证据不足</th><th>符合比例</th></tr></thead><tbody>${r.comparison.map(c=>`<tr><td>${escapeHTML(c.name)}</td><td>${c.selected_ids.map(i=>'P'+i).join('、')||'无候选'}</td><td>${c.confirmed_count} / ${c.selected_count}</td><td>${c.violated_count} / ${c.unknown_count}</td><td>${c.confirmed_fraction==null?'不适用（空候选）':percent(c.confirmed_fraction)}</td></tr>`).join('')}</tbody></table></div>
    ${JSON.stringify(r.comparison[1].selected_ids)===JSON.stringify(r.comparison[2].selected_ids)?'<p class="notice info">本次加入任务约束未进一步改变候选名单；不能据此证明下游任务约束提升了选择效果。</p>':''}<p class="muted-note">所有符合要求的配置均保留；没有通过配置时明确显示为空，不自动放宽阈值。留出验收仅针对这份数据、固定模型与划分。</p></section>
    <section class="card"><h2>每个候选的选择依据</h2>${rows.map((row,i)=>`<details><summary>P${row.candidate.id} · ${escapeHTML(row.candidate.parameter_summary)}　筛选 ${pBadge(row.status)}　验收 ${pBadge(confirm[i].status)}</summary><div class="table-scroll"><table><thead><tr><th>要求</th><th>筛选：观测值与上限</th><th>验收：观测值与上限</th></tr></thead><tbody>${row.checks.map((c,j)=>`<tr><td>${escapeHTML(c.label)}${c.unit?'（'+escapeHTML(c.unit)+'）':''}</td><td>${escapeHTML(c.reason)}</td><td>${escapeHTML(confirm[i].checks[j].reason)}</td></tr>`).join('')}</tbody></table></div></details>`).join('')}</section>
    <section class="card"><h2>原始／含水印联合指标与实际提取</h2><div class="purpose-grid"><div class="field"><label for="purpose-phase-result">评价分区</label><select id="purpose-phase-result"><option value="confirmation">独立验收</option><option value="selection">参数筛选</option></select></div><div class="field"><label for="purpose-condition-result">扰动条件</label><select id="purpose-condition-result">${p.research.conditions.map(c=>`<option value="${c.id}">${escapeHTML(c.name)}</option>`).join('')}</select></div></div><div id="purpose-measurements"></div></section>
    <section class="card"><h2>模型参照与运行成本</h2><div class="table-scroll"><table><thead><tr><th>分区</th><th>干净模型 ${escapeHTML(u.task_metric_schema.name)}</th><th>训练集简单参照</th></tr></thead><tbody>${['selection','confirmation'].map(k=>`<tr><td>${purposePhases[k]}</td><td>${number(r.baselines[k].clean_model[u.task_metric])}</td><td>${number(r.baselines[k].training_only_simple_reference[u.task_metric])}</td></tr>`).join('')}</tbody></table></div><p>总耗时 ${number(r.resources.wall_seconds,2)} 秒；独立执行进程峰值内存 ${number(r.resources.process_peak_rss_bytes/1024**2,1)} MiB；数值库线程数 1。</p><p class="muted-note">简单参照由训练集多数类或均值产生。耗时包含训练、嵌入、存盘与评价；峰值内存含依赖加载，不是算法单独成本。验证与导出耗时另计。</p><details><summary>解释范围与限制</summary>${p.notes.map(n=>`<p>${escapeHTML(n)}</p>`).join('')}<p>固定的线性 Ridge 模型；只检验嵌入字段的噪声和舍入，不覆盖任意攻击。重复反映密钥与噪声变化，不能当作独立样本置信区间。</p></details></section>`;
  pEl('phase-result').addEventListener('change',pMeasurements);pEl('condition-result').addEventListener('change',pMeasurements);
  pEl('verify').addEventListener('click',async()=>{pEl('verify').disabled=true;try{const v=await api(`/api/purpose/${r.id}/verify`,{method:'POST',body:'{}'});pEl('verify-result').textContent=`核对通过：${v.artifact_files} 个产物，分区无重叠，冻结名单复算一致。`;}catch(e){pEl('verify-result').textContent=e.message;}finally{pEl('verify').disabled=false;}});pMeasurements();
}
function pMeasurements(){
  const r=purposeUI.report,phase=pVal('phase-result'),condition=pVal('condition-result'),m=r.plan.purpose.task_metric;
  const rows=r.trials[phase].map(t=>({t,c:t.conditions.find(c=>c.condition_id===condition)}));
  pEl('measurements').innerHTML=`<div class="table-scroll"><table><thead><tr><th>候选 / 重复</th><th>消息 BER</th><th>原始 ${escapeHTML(m)}</th><th>含水印 ${escapeHTML(m)}</th><th>配对损失</th><th>数据 RMSE</th></tr></thead><tbody>${rows.map(({t,c})=>`<tr><td>P${t.parameter_index} / ${t.repeat}</td>${c?.status==='completed'?`<td>${number(c.detection.payload_ber)}</td><td>${number(c.task.original[m])}</td><td>${number(c.task.watermarked[m])}</td><td>${number(c.task.delta[m]*(r.plan.purpose.task_metric_schema.higher_is_better?-1:1)*(r.plan.purpose.task_metric_schema.unit==='fraction'?100:1))}</td><td>${number(c.incremental_rmse)}</td>`:`<td colspan="5">${escapeHTML(c?.error||t.error||'评价缺失；不按零处理')}</td>`}</tr>`).join('')}</tbody></table></div>
    <p class="muted-note">原始／含水印为同一扰动条件的两个分支。分类指标原值为 0–1，损失为百分点；回归 MAE/RMSE 使用目标单位，R² 无量纲。</p>
    <details><summary>逐次提取的水印消息、对照与文件</summary>${rows.map(({t,c})=>`<details><summary>P${t.parameter_index} · 重复 ${t.repeat} · ${escapeHTML(c?.status==='completed'?'BER '+number(c.detection.payload_ber):'评价失败')}</summary>${c?.status==='completed'?`<pre>${escapeHTML(c.detection.extracted_text??'UTF-8 无效，实际字节 hex: '+c.detection.payload_hex)}</pre><p>位错误 ${c.detection.payload_bit_errors} / ${c.detection.payload_bits}；CRC ${c.detection.crc_pass?'有效':'不符'}；未嵌入对照 BER ${number(c.controls.original.payload_ber)}；错误密钥 BER ${number(c.controls.wrong_key.payload_ber)}。</p><div class="selection-links">${pLink(r.id,t.directory+'/watermarked.csv','含水印 CSV')}${pLink(r.id,t.directory+'/'+condition+'/predictions.csv','两侧预测')}${pLink(r.id,t.directory+'/'+condition+'/columns.npz','扰动后的两侧载体列')}${pLink(r.id,t.directory+'/'+condition+'/report.json','指标明细')}${pLink(r.id,t.directory+'/'+condition+'/extracted_watermark.txt','实际提取消息')}</div>`:`<p>${escapeHTML(c?.error||t.error||'无完整产物')}</p>`}</details>`).join('')}</details>`;
}
function initializePurpose(){
  pTaskMetrics();
  pEl('form').addEventListener('input',pInvalid);pEl('form').addEventListener('change',pInvalid);
  pEl('dataset').addEventListener('change',()=>pLoadData(pVal('dataset')).catch(e=>pError(e.message)));
  pEl('task').addEventListener('change',pTaskMetrics);pEl('metric').addEventListener('change',pMetricUnit);
  ['label','id'].forEach(n=>pEl(n).addEventListener('change',()=>pRefreshFeatures()));
  pEl('column').addEventListener('change',pCarrier);
  pEl('new').addEventListener('click',()=>{if(location.hash==='#purpose')openPurpose('',state.routeRequest).catch(e=>pError(e.message));});
  pEl('examples').addEventListener('click',async event=>{const button=event.target.closest('[data-purpose-example]');if(!button||purposeUI.busy)return;pSetBusy(true);pInvalid();pError('');try{
    const result=await api(`/api/purpose/examples/${button.dataset.purposeExample}/import`,{method:'POST',body:'{}'});const info=await pWaitImport(result.dataset);await pDatasets(info.id,result.preset);pEl('import-status').textContent='示例已导入，探索性用途要求与参数已填写。预检后再执行。';
  }catch(e){pError(e.message);}finally{pSetBusy(false);}});
  pEl('upload').addEventListener('change',async()=>{const file=pEl('upload').files[0];if(!file)return;pSetBusy(true);pInvalid();pError('');try{validateUpload(file);const pending=await sendFile('/api/datasets?filename='+encodeURIComponent(file.name),file,p=>pEl('import-status').textContent=`上传 ${p}%`);const info=await pWaitImport(pending);await pDatasets(info.id);pEl('import-status').textContent='上传完成，请检查字段与用途要求。';}catch(e){pError(e.message);}finally{pSetBusy(false);pEl('upload').value='';}});
  pEl('form').addEventListener('submit',async event=>{event.preventDefault();if(purposeUI.busy)return;pSetBusy(true);pError('');pInvalid();try{
    const request=pRequest(),fingerprint=JSON.stringify(request),result=await api('/api/purpose/preview',{method:'POST',body:JSON.stringify(request)});
    if(fingerprint!==JSON.stringify(pRequest()))throw new Error('预检期间配置发生改变，请重新预检。');purposeUI.preview={request,preview_sha256:result.preview_sha256};const p=result.plan;
    pEl('preview-result').innerHTML=`<div class="notice"><b>预检完成：${p.estimate.embeddings} 次嵌入，${p.estimate.evaluations} 次联合评价。</b><p>训练 ${p.split.row_counts.train} 行，筛选 ${p.split.row_counts.selection} 行，独立验收 ${p.split.row_counts.confirmation} 行。消息 ${p.watermark.payload_bits} bit，编码后 ${p.watermark.coded_bits} bit；各参数在两个评价分区均有足够容量。</p><p>固定后将自动完成筛选和验收，不在中途修改阈值。${p.split.mixed_label_groups?`保留 ${p.split.mixed_label_groups} 个含冲突标签的相同特征／实体组，整组分配。`:''}</p></div>`;
  }catch(e){pError(e.message);}finally{pSetBusy(false);}});
  pEl('start').addEventListener('click',async()=>{if(!purposeUI.preview||purposeUI.busy)return;pSetBusy(true);pError('');try{
    if(JSON.stringify(purposeUI.preview.request)!==JSON.stringify(pRequest()))throw new Error('配置已改变，请重新预检。');const job=await api('/api/purpose',{method:'POST',body:JSON.stringify(purposeUI.preview)});pInvalid();location.hash=`purpose/${job.id}`;
  }catch(e){pError(e.message);}finally{pSetBusy(false);}});
}
