"use strict";

// Batch controls use the same dataset/roles/task form as the single-run workflow.
const batchUI = {timer:null, data:null, sort:'index', descending:false, metric:null};
function batchMode(){return $('#experiment-mode').value==='batch';}
function batchStrengths(){return $('#batch-strengths').value.trim().split(/[\s,，;；]+/).filter(Boolean).map(Number);}
function batchVariants(){return batchStrengths().map(q=>({method:'QIM',strength:q})).concat($('#batch-lsb').checked?[{method:'LSB',strength:1}]:[]);}
function batchProblem(step=2){
  if(!batchMode())return '';
  const strengths=batchStrengths(),max=state.catalog?.batch_experiments?.max_variants||20;
  if(!strengths.length||strengths.length+Number($('#batch-lsb').checked)>max)return `请填写 1–${max} 组参数（包括 LSB）。`;
  if(strengths.some(q=>!Number.isFinite(q)||q<1e-6||q>1e6))return 'QIM 步长需在 0.000001 到 1000000 之间。';
  if(new Set(strengths).size!==strengths.length)return 'QIM 步长不能重复。';
  if($('#preserve-integer').checked&&strengths.some(q=>!Number.isInteger(q)))return '保持整数时，各组 QIM 步长均需为整数。';
  const field=state.dataset?.fields?.find(f=>f.name===$('#column').value);
  if($('#batch-lsb').checked&&(field?.kind!=='integer'||!$('#preserve-integer').checked))return '加入 LSB 需选择整数列并保持整数；小数列可取消 LSB，仅扫描 QIM。';
  if(step>=3&&taskSpec()?.configuration!=='numeric_holdout')return '批量联合对比请选择通用分类或回归任务。';
  return researchProblem();
}
function batchCapacityConfigurations(){
  const c=configuration();
  if(!batchMode())return [c];
  const problem=batchProblem(2);if(problem)throw new Error(problem);
  return batchVariants().map(v=>({...c,...v}));
}
function batchBody(){return {configuration:configuration(),qim_strengths:batchStrengths(),include_lsb:$('#batch-lsb').checked,...(researchEnabled()?{research:researchSpec()}:{})};}
function syncBatchControls(){
  const busy=state.busy||state.uploading,mode=batchMode();
  for(const id of ['experiment-mode','batch-strengths','batch-lsb','bike-example'])$('#'+id).disabled=busy;
  $('#experiment-mode option[value="batch"]').disabled=!state.dataset?.fields||$('#task-type').value==='shopper';
  $('#batch-settings').hidden=!mode;
  $('#single-method-field').hidden=mode;
  $('#single-strength-field').hidden=mode;
  syncResearchControls();
  $('#batch-config-error').textContent=batchProblem(2);
}
function batchConfirmation(){
  if(researchEnabled())return researchConfirmation();
  return `<section class="confirmation-group"><header><h3>批量实验 · ${batchVariants().length} 组</h3><button class="text-button" data-edit-step="2" type="button" ${state.busy?'disabled':''}>修改</button></header><p>${batchVariants().map(v=>`${v.method} · ${number(v.strength)}`).join(' / ')}</p><p class="muted-note">首组建立参照后，其余组复用完全相同的模型、测试行和真实目标。各组从原始 CSV 独立嵌入，不叠加水印。每组保存一份含水印 CSV 与独立凭据。</p></section>`;
}
async function startBatch(){
  if(state.busy||state.uploading)return;
  state.busy=true;syncControls();error('');
  try{
    const batch=await api('/api/batches',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(batchBody())});
    location.hash=`batch/${batch.id}`;
  }catch(e){error(e.message);}finally{state.busy=false;syncControls();}
}
function stopBatchPolling(){clearTimeout(batchUI.timer);batchUI.timer=null;}
async function openBatch(id,request){
  $('#batch-result').innerHTML='<div class="empty-state">正在读取批量结果…</div>';
  if(!/^[a-f0-9]{32}$/.test(id||'')){
    $('#batch-result').innerHTML='<div class="empty-state"><h2>批次编号无效</h2><a class="text-link" href="#batches">返回批量记录</a></div>';return;
  }
  const poll=async()=>{
    try{
      const b=await api(`/api/batches/${id}`);
      if(request!==state.routeRequest)return;
      if(batchUI.data?.id!==id){batchUI.metric=null;batchUI.sort='index';batchUI.descending=false;}
      const wasFinished=batchUI.data?.id===b.id && !['queued','running'].includes(batchUI.data.status);
      batchUI.data=b;renderBatch(b);
      if(!wasFinished && !['queued','running'].includes(b.status)) refreshHistory().catch(e=>error(e.message));
      if(['queued','running'].includes(b.status))batchUI.timer=setTimeout(poll,1000);
    }catch(e){
      if(request!==state.routeRequest)return;
      $('#batch-result').innerHTML=`<div class="empty-state"><h2>暂时无法读取批量结果</h2><p>${escapeHTML(e.message)}</p><button id="retry-batch" class="button secondary" type="button">重新连接</button> <a class="text-link" href="#batches">批量记录</a></div>`;
      $('#retry-batch').addEventListener('click',()=>openBatch(id,request));
    }
  };
  await poll();
}
const batchStatus=s=>({queued:'等待执行',running:'执行中',completed:'已完成',partial:'部分完成',failed:'失败',skipped:'未执行',interrupted:'已中断'}[s]||s);
async function refreshBatches(){
  const batches=await api('/api/batches');
  $('#batch-list').innerHTML=batches.length?`<div class="history-table-wrap"><table class="batch-history"><thead><tr><th>数据 / 批次</th><th>嵌入字段</th><th>状态</th><th>已完成</th><th>操作</th></tr></thead><tbody>${batches.map(b=>`<tr><td><strong>${escapeHTML(b.filename)}</strong><small class="hash">${clock(b.created_at)} · ${b.id.slice(0,8)}</small></td><td>${escapeHTML(b.column)}</td><td>${batchStatus(b.status)}</td><td>${b.completed} / ${b.total}</td><td><a class="text-link" href="#batch/${b.id}">查看联合对比 →</a></td></tr>`).join('')}</tbody></table></div>`:'<div class="empty-state"><h2>还没有批量实验</h2><p>在水印配置中选择「批量参数实验」，或使用共享单车回归示例。</p><a class="button secondary" href="#workspace">创建实验 →</a></div>';
}
function batchValue(row,key){
  if(key==='index'||key==='strength')return row[key];
  if(key==='ber')return row.detection?.payload_ber;
  if(key==='distortion')return row.distortion?.rmse;
  if(key==='time')return row.timings?.total_seconds;
  return row.task?.watermarked?.[key];
}
function renderBatch(b){
  if(b.research){renderResearch(b);return;}
  const finished=b.variants.filter(r=>r.status==='completed'),active=['queued','running'].includes(b.status);
  const primary=b.metric_schema.find(m=>m.id===batchUI.metric)||b.metric_schema[0];
  batchUI.metric=primary.id;
  const metricOptions=b.metric_schema.map(m=>`<option value="${escapeHTML(m.id)}" ${m.id===primary.id?'selected':''}>${escapeHTML(m.name)} 变化</option>`).join('');
  const statusRow=b.variants.find(r=>r.status==='running');
  const progress=b.variants.filter(r=>['completed','failed','skipped','interrupted'].includes(r.status)).length;
  const totalSeconds=finished.reduce((sum,r)=>sum+r.timings.total_seconds,0);
  $('#batch-result').innerHTML=`<div class="result-heading"><div><a class="text-link" href="#batches">← 批量实验</a><h1>联合对比结果</h1><p>${escapeHTML(b.filename)} · ${escapeHTML(b.configuration.column)} · ${b.id.slice(0,8)}</p></div><div class="result-actions"><a class="button secondary" id="batch-csv" href="/api/batches/${b.id}/files/comparison.csv" download>对比表 CSV ↓</a><a class="button secondary" href="/api/batches/${b.id}/files/comparison.json" download>完整 JSON ↓</a></div></div>
    ${b.error?`<div class="notice error">${escapeHTML(b.error)}</div>`:''}
    <div class="metrics-grid"><div class="metric"><div class="label">完成进度</div><div class="value">${finished.length} / ${b.total}</div><div class="caption">${batchStatus(b.status)}${statusRow?` · ${statusRow.method} ${statusRow.strength} · ${labels[statusRow.stage]||'等待执行'}`:''}</div></div><div class="metric"><div class="label">共同测试集</div><div class="value">${b.baseline?b.baseline.binding.evaluation_rows.toLocaleString():'—'}</div><div class="caption">相同模型、测试行、目标与原始预测</div></div><div class="metric"><div class="label">水印提取 · BER = 0</div><div class="value">${finished.filter(r=>r.detection.payload_ber===0).length} / ${finished.length}</div><div class="caption">未扰动成品，逐组实际提取</div></div><div class="metric"><div class="label">运行累计耗时</div><div class="value">${number(totalSeconds,1)} s</div><div class="caption">含首组建模；其余组复用模型</div></div></div>
    ${active?`<progress class="batch-progress" max="${b.total*100}" value="${progress*100+(statusRow?.progress||0)}" aria-label="批量实验进度"></progress><p class="muted-note">批次在服务器执行；关闭页面后，可从批量记录继续查看。</p>`:''}
    ${b.watermark_feature_used?'':'<div class="notice info">当前水印列未进入任务特征，因此任务指标预计保持不变。</div>'}
    <section class="card batch-chart-card"><div class="card-heading"><div><h2>数据失真与任务效用</h2><p class="muted-note">横轴为嵌入字段实际 RMSE；纵轴为含水印 − 原始的任务指标差值。</p></div><div class="field"><label for="batch-metric">查看指标</label><select id="batch-metric">${metricOptions}</select></div></div><div id="batch-chart"></div><p class="muted-note">QIM 的连线按实际失真排序，仅辅助阅读；LSB 为独立基线。每组仅运行一次且水印凭据独立，曲线用于描述本批结果。${b.configuration.bounds?.some(v=>v!=null)?'边界限制会使各步长的可嵌入行数不同。':''}</p></section>
    <section class="card batch-table-card"><div class="card-heading"><div><h2>参数与联合指标</h2><p class="muted-note">点击列标题排序。任务单元格依次显示含水印值、相对原始值的差值。</p></div></div><div id="batch-table" class="table-scroll"></div><p class="muted-note">BER 为 UTF-8 消息位错误率；原始数据未嵌入消息，因此不设 BER。总耗时包含文件处理、提取对照及任务评价，首组还包含建模；不据此直接比较算法速度。</p></section>
    <details class="card result-details"><summary>共享配置与复现依据</summary><p>水印消息：<span class="batch-reference">${escapeHTML(b.configuration.message)}</span></p><p class="muted-note">数据、消息、目标与特征配置固定。原始训练集建模一次；每组核对模型、划分及测试行真实目标和原始预测。私钥保存在服务器。</p>${b.provenance?`<p class="muted-note">${escapeHTML(b.provenance.title)} · ${escapeHTML(b.provenance.license)} · <a class="text-link" href="${escapeHTML(b.provenance.source_url)}" target="_blank" rel="noreferrer">数据来源 ↗</a><br>${escapeHTML(b.provenance.evaluation_scope)}</p>`:''}<pre class="watermark-text hash">${escapeHTML(JSON.stringify({configuration:b.configuration,baseline:b.baseline,batch_engine:b.batch_engine,key_policy:b.key_policy,provenance:b.provenance},null,2))}</pre></details>`;
  renderBatchChart(b,primary);renderBatchTable(b);
  $('#batch-metric').addEventListener('change',()=>{batchUI.metric=$('#batch-metric').value;renderBatchChart(b,b.metric_schema.find(m=>m.id===batchUI.metric));});
}
function renderBatchTable(b){
  const sortable=(title,key)=>`<button type="button" class="sort-button" data-sort="${escapeHTML(key)}">${title}${batchUI.sort===key?(batchUI.descending?' ↓':' ↑'):' ↕'}</button>`;
  const delta=(v,m)=>v==null?'—':m.unit==='fraction'?pp(v):`${v>0?'+':''}${number(v,5)}`;
  const rows=[...b.variants].sort((a,z)=>{
    const av=batchValue(a,batchUI.sort),zv=batchValue(z,batchUI.sort);
    if(av==null)return zv==null?a.index-z.index:1;if(zv==null)return -1;
    return (batchUI.descending?-1:1)*(av-zv)||a.index-z.index;
  });
  $('#batch-table').innerHTML=`<table class="batch-comparison"><thead><tr><th>${sortable('方法 / 步长','index')}</th><th>${sortable('消息 BER ↓','ber')}</th><th>${sortable('数据 RMSE ↓','distortion')}</th>${b.metric_schema.map(m=>`<th>${sortable(`${escapeHTML(m.name)} ${m.higher_is_better?'↑':'↓'}`,m.id)}</th>`).join('')}<th>${sortable('总耗时 (s)','time')}</th><th>实际提取消息 / 操作</th></tr></thead><tbody>
    ${b.baseline?`<tr class="original-baseline"><td><strong>原始数据</strong><small>共同对照</small></td><td>—</td><td>0</td>${b.metric_schema.map(m=>`<td>${number(b.baseline.metrics[m.id],6)}<small>基准值</small></td>`).join('')}<td>—</td><td>未嵌入</td></tr>`:''}
    ${rows.map(r=>`<tr data-variant="${r.index}" id="variant-${r.index}"><td><strong>${r.method} · ${number(r.strength)}</strong><small>${batchStatus(r.status)}</small><small>载体 ${r.carrier_rows.toLocaleString()} 行</small></td>${r.status==='completed'?`<td class="${r.detection.payload_ber?'negative':'good'}">${number(r.detection.payload_ber,6)}</td><td>${number(r.distortion.rmse,6)}<small>最大 ${number(r.distortion.max_abs)}</small></td>${b.metric_schema.map(m=>`<td>${number(r.task.watermarked[m.id],6)}<small class="${r.task.delta[m.id]*(m.higher_is_better?1:-1)<0?'negative':''}">Δ ${delta(r.task.delta[m.id],m)}</small></td>`).join('')}<td>${number(r.timings.total_seconds,2)}<details><summary>耗时明细</summary><small>嵌入及写盘 ${number(r.timings.embedding_seconds,2)} s<br>提取及对照 ${number(r.timings.detection_controls_seconds,2)} s<br>${r.trained_in_this_run?'建模':'加载模型'} ${number(r.timings.training_seconds,2)} s</small></details></td><td><details class="batch-message"><summary>${escapeHTML(extractionText(r.detection).slice(0,24))}${extractionText(r.detection).length>24?'…':''}</summary><pre>${escapeHTML(extractionText(r.detection))}</pre><small>${r.detection.payload_bit_errors} 错误位 / ${r.detection.payload_bits} 消息位</small></details><a class="text-link" href="#result/${r.run_id}">单组详情 →</a></td>`:`<td colspan="${b.metric_schema.length+5}"><span class="negative">${escapeHTML(r.error||'等待本组运行结果')}</span>${r.run_id?`<small class="hash">运行 ${r.run_id}</small>`:''}</td>`}</tr>`).join('')}</tbody></table>`;
  $('#batch-table').querySelectorAll('[data-sort]').forEach(button=>button.addEventListener('click',()=>{
    const key=button.dataset.sort;batchUI.descending=batchUI.sort===key?!batchUI.descending:false;batchUI.sort=key;renderBatchTable(b);
  }));
}
function renderBatchChart(b,m){
  const scale=m.unit==='fraction'?100:1;
  const points=b.variants.filter(r=>r.status==='completed'&&r.task.delta[m.id]!=null).map(r=>({r,x:r.distortion.rmse,y:r.task.delta[m.id]*scale}));
  if(!points.length){$('#batch-chart').innerHTML='<p class="empty-state">暂无可绘制的指标。未定义值与失败参数组不记为零。</p>';return;}
  const width=820,height=340,left=90,right=28,top=35,bottom=62;
  const maxX=Math.max(...points.map(p=>p.x),0.001)*1.12;
  let minY=Math.min(0,...points.map(p=>p.y)),maxY=Math.max(0,...points.map(p=>p.y));
  const pad=(maxY-minY||Math.max(Math.abs(maxY)*0.1,1e-4))*.18;minY-=pad;maxY+=pad;
  const x=v=>left+v/maxX*(width-left-right),y=v=>height-bottom-(v-minY)/(maxY-minY)*(height-top-bottom);
  const fmt=v=>v===0?'0':Math.abs(v)<0.001?v.toExponential(1):Number(v.toPrecision(4)).toString();
  const grid=Array.from({length:5},(_,i)=>{
    const xv=maxX*i/4,yv=minY+(maxY-minY)*i/4;
    return `<line x1="${left}" y1="${y(yv)}" x2="${width-right}" y2="${y(yv)}" stroke="#e1e9ed"/><text x="${left-12}" y="${y(yv)+4}" text-anchor="end">${fmt(yv)}</text><text x="${x(xv)}" y="${height-bottom+22}" text-anchor="middle">${fmt(xv)}</text>`;
  }).join('');
  const qim=points.filter(p=>p.r.method==='QIM').sort((a,z)=>a.x-z.x);
  const line=qim.length>1?`<polyline points="${qim.map(p=>`${x(p.x)},${y(p.y)}`).join(' ')}" fill="none" stroke="#087c7d" stroke-width="1.5" stroke-dasharray="5 4"/>`:'';
  const markers=points.map(p=>{
    const color=p.r.detection.payload_ber>0?'#b53b38':p.r.method==='QIM'?'#087c7d':'#be7521';
    const tip=`${p.r.method} 步长 ${p.r.strength}；数据 RMSE ${number(p.x,6)}；${m.name} 变化 ${fmt(p.y)}${scale===100?' pp':''}；BER ${number(p.r.detection.payload_ber,6)}`;
    const shape=p.r.method==='QIM'?`<circle cx="${x(p.x)}" cy="${y(p.y)}" r="6"/>`:`<rect x="${x(p.x)-5}" y="${y(p.y)-5}" width="10" height="10"/>`;
    return `<a href="#result/${p.r.run_id}" tabindex="0" aria-label="${escapeHTML(tip)}" fill="${color}" stroke="white" stroke-width="1.5"><title>${escapeHTML(tip)}</title>${shape}</a>`;
  }).join('');
  $('#batch-chart').innerHTML=`<div class="chart-legend"><span class="qim-key">● QIM</span><span class="lsb-key">■ LSB</span><span>◇ 原始基准</span><span class="negative">红色：BER &gt; 0</span></div><div class="chart-scroll"><svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${escapeHTML(m.name)} 变化与数据 RMSE；详细数值见下方对比表"><text x="${left}" y="18">Δ ${escapeHTML(m.name)}${scale===100?' (pp)':''} · ${m.higher_is_better?'正值表示提高':'负值表示改善'}</text>${grid}<line x1="${left}" y1="${y(0)}" x2="${width-right}" y2="${y(0)}" stroke="#7e929f" stroke-dasharray="3 3"/><line x1="${left}" y1="${top}" x2="${left}" y2="${height-bottom}" stroke="#8b9da6"/>${line}<path d="M ${x(0)} ${y(0)-5} l 5 5 -5 5 -5 -5 Z" fill="#8b9da6"/>${markers}<text x="${width/2}" y="${height-12}" text-anchor="middle">实际数据 RMSE（${escapeHTML(b.configuration.column)} 原始单位）</text></svg></div>`;
}
function initializeBatches(){
  initializeResearch();
  $('#experiment-mode').addEventListener('change',()=>{
    if(batchMode()){$('#method').value='QIM';renderMethod();}
    refreshCapacity();
  });
  $('#batch-strengths').addEventListener('input',refreshCapacity);
  $('#batch-lsb').addEventListener('change',refreshCapacity);
  $('#refresh-batches').addEventListener('click',()=>refreshBatches().catch(e=>error(e.message)));
  $('#bike-example').addEventListener('click',async()=>{
    if(state.busy||state.uploading)return;
    state.uploading=true;syncControls();error('');
    try{
      const result=await api('/api/examples/bike-regression/import',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});
      $('#import-progress').hidden=false;
      const info=await waitForImport(result.dataset);
      state.uploading=false;
      const {batch,...config}=result.preset;
      await restoreConfiguration({dataset:info,configuration:{...config,dataset_id:info.id}});
      $('#experiment-mode').value='batch';$('#batch-strengths').value=batch.qim_strengths.join(', ');$('#batch-lsb').checked=batch.include_lsb;
      goStep(1,true,false);refreshCapacity();await refreshDatasets();
      $('#dataset-summary').insertAdjacentHTML('beforeend',`<p class="muted-note">真实回归：目标 cnt（小时租借数量）；已排除 casual、registered。湿度恢复为整数百分数。随机留出评价输入扰动，不作为未来预测。<a class="text-link" href="${escapeHTML(result.provenance.source_url)}" target="_blank" rel="noreferrer">UCI 数据来源 ↗</a></p>`);
    }catch(e){error(e.message);}finally{state.uploading=false;syncControls();}
  });
}
