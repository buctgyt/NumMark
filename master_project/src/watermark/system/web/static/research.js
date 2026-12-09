"use strict";

const researchUI={batch:null,condition:'clean',metric:null};
function researchEnabled(){return batchMode()&&$('#research-enabled').checked;}
function researchValues(id){return $('#'+id).value.trim().split(/[\s,，;；]+/).filter(Boolean).map(Number);}
function researchSpec(){return {repeats:Number($('#research-repeats').value),seed:Number($('#research-seed').value),noise:researchValues('research-noise'),rounding:researchValues('research-rounding')};}
function researchProblem(){
  if(!researchEnabled())return '';
  const s=researchSpec(),trials=batchVariants().length*s.repeats,conditions=1+s.noise.length+s.rounding.length;
  if(!Number.isInteger(s.repeats)||s.repeats<1||s.repeats>20)return '独立实验次数需为 1–20 的整数。';
  if(!$('#research-seed').value.trim()||!Number.isInteger(s.seed)||s.seed<0||s.seed>4294967295)return '扰动种子需为 0–4294967295 的整数。';
  for(const values of [s.noise,s.rounding]){
    if(values.length>4)return '每类扰动最多设置 4 个强度。';
    if(values.some(v=>!Number.isFinite(v)||v<1e-6||v>1e6))return '扰动强度需在 0.000001 到 1000000 之间。';
    if(new Set(values).size!==values.length)return '同种扰动的强度不能重复。';
  }
  if($('#preserve-integer').checked&&s.rounding.some(v=>!Number.isInteger(v)))return '保持整数时，舍入步长需为整数。';
  if(trials>60||trials*conditions>300)return '每批最多 60 次嵌入、300 次联合评价，请减少实验规模。';
  return '';
}
function syncResearchControls(){
  const enabled=researchEnabled(),busy=state.busy||state.uploading;
  $('#research-settings').hidden=!enabled;
  for(const id of ['research-enabled','research-repeats','research-seed','research-noise','research-rounding'])$('#'+id).disabled=busy;
  const s=researchSpec(),trials=batchVariants().length*s.repeats,conditions=1+s.noise.length+s.rounding.length;
  $('#research-estimate').textContent=`${batchVariants().length} 组参数 × ${s.repeats} 次重复 = ${trials} 次嵌入；含无扰动对照共 ${trials*conditions} 次联合评价。每次嵌入保存独立 CSV；启动前会检查产物规模与磁盘空间。`;
}
function researchConfirmation(){
  const s=researchSpec(),trials=batchVariants().length*s.repeats;
  return `<section class="confirmation-group"><header><h3>重复实验 · ${trials} 次嵌入</h3><button class="text-button" data-edit-step="2" type="button" ${state.busy?'disabled':''}>修改</button></header><p>${batchVariants().map(v=>`${v.method} · ${number(v.strength)}`).join(' / ')}；各重复 ${s.repeats} 次。</p><p>噪声 σ：${s.noise.join('、')||'关闭'}；舍入步长：${s.rounding.join('、')||'关闭'}；扰动种子 ${s.seed}。</p><p class="muted-note">共 ${trials*(1+s.noise.length+s.rounding.length)} 次联合评价。模型、测试行与目标固定；每次独立嵌入并保存凭据，同次重复的各参数共享噪声。关闭页面后服务器继续执行。</p></section>`;
}
function initializeResearch(){
  for(const id of ['research-enabled','research-repeats','research-seed','research-noise','research-rounding']){
    $('#'+id).addEventListener(id==='research-enabled'?'change':'input',()=>{syncControls();refreshCapacity();});
  }
}
function researchStat(s,scale=1){
  if(s?.mean==null)return '—';
  return `${number(s.mean*scale,6)} <small>± ${s.sd==null?'—':number(s.sd*scale,6)} · n=${s.n}/${s.expected}</small>`;
}
function renderResearch(b){
  if(researchUI.batch!==b.id){researchUI.batch=b.id;researchUI.condition='clean';researchUI.metric=null;}
  const m=b.metric_schema.find(m=>m.id===researchUI.metric)||b.metric_schema.find(m=>m.id==='rmse')||b.metric_schema[0];
  researchUI.metric=m.id;
  const conditions=b.variants.flatMap(r=>r.conditions||[]),complete=conditions.filter(c=>c.status==='completed').length;
  const failed=conditions.filter(c=>['failed','skipped','interrupted'].includes(c.status)).length;
  const active=['queued','running'].includes(b.status),running=b.variants.find(r=>r.status==='running');
  $('#batch-result').innerHTML=`<div class="result-heading"><div><a class="text-link" href="#batches">← 批量实验</a><h1>重复实验与扰动联合评价</h1><p>${escapeHTML(b.filename)} · ${escapeHTML(b.configuration.column)} · ${b.id.slice(0,8)}</p></div><div class="result-actions">${!active?`<a class="button primary" href="#selection/batch-${b.id}">按用途筛选 →</a>`:''}<a id="batch-csv" class="button secondary" href="/api/batches/${b.id}/files/comparison.csv" download>汇总 CSV ↓</a><a class="button secondary" href="/api/batches/${b.id}/files/trials.csv" download>逐次 CSV ↓</a><a class="button secondary" href="/api/batches/${b.id}/files/comparison.json" download>完整 JSON ↓</a></div></div>
    ${b.error?`<div class="notice error">${escapeHTML(b.error)}</div>`:''}
    <div class="metrics-grid"><div class="metric"><div class="label">联合评价完成</div><div class="value">${complete} / ${b.research.evaluation_count}</div><div class="caption">${batchStatus(b.status)} · ${failed} 项失败／未完成${running?` · 第 ${running.repeat_index} 次 ${running.method} ${running.strength}`:''}</div></div><div class="metric"><div class="label">独立重复</div><div class="value">${b.research.repeats} 次</div><div class="caption">${b.parameters.length} 组参数；各次独立水印凭据</div></div><div class="metric"><div class="label">固定测试集</div><div class="value">${b.baseline?b.baseline.binding.evaluation_rows.toLocaleString():'—'}</div><div class="caption">原始数据训练一次；相同模型和目标</div></div><div class="metric"><div class="label">扰动条件</div><div class="value">${b.research.conditions.length} 类／档</div><div class="caption">含无扰动对照；只改变嵌入字段</div></div></div>
    ${active?`<progress class="batch-progress" max="${b.research.evaluation_count}" value="${complete+failed}" aria-label="联合评价进度"></progress><p class="muted-note">服务器持续执行，可离开页面后从批量记录返回。</p>`:''}
    ${b.watermark_feature_used?'':'<div class="notice info">水印列未进入任务特征，任务指标预计保持不变。</div>'}
    <section class="card research-results"><div class="card-heading"><div><h2>水印提取与任务影响</h2><p class="muted-note">先选择扰动条件，再比较方法。均值 ± 样本标准差；n 是有效重复次数。</p></div></div>
      <div class="field-grid"><div class="field"><label for="research-condition">扰动条件</label><select id="research-condition">${b.research.conditions.map(c=>`<option value="${c.id}" ${c.id===researchUI.condition?'selected':''}>${escapeHTML(c.name)}</option>`).join('')}</select></div><div class="field"><label for="research-metric">任务指标</label><select id="research-metric">${b.metric_schema.map(x=>`<option value="${x.id}" ${x.id===m.id?'selected':''}>${escapeHTML(x.name)} ${x.higher_is_better?'↑':'↓'}</option>`).join('')}</select></div></div>
      <div class="research-protocol"><strong>对照关系</strong><p>原始 → 扰动原始　／　含水印 → 扰动含水印</p><p>水印增量 = 扰动含水印 − 扰动原始；总变化 = 扰动含水印 − 未扰动原始。</p><p class="muted-note">同次重复共享噪声，两个分支采用相同舍入及边界规则。标签、测试行和模型固定。无扰动条件中的两分支分别是原始与含水印数据。</p></div>
      <div id="research-chart"></div><div id="research-summary" class="table-scroll"></div>
      <p class="muted-note">图中误差棒为 ±1 标准差，不是置信区间；少于 2 次有效重复不显示标准差。统计仅反映当前数据、模型及划分下的凭据／噪声波动，不代表跨数据集泛化。缺失或未定义指标显示「—」，不计为零。</p>
    </section>
    <details class="card research-trials"><summary>逐次结果 · 提取消息、BER 与任务对照</summary><p class="muted-note">与上方选中的扰动条件一致。每行保留独立运行编号及产物；无效 UTF-8 显示实际字节。</p><div id="research-trials-table" class="table-scroll"></div></details>
    <details class="card result-details"><summary>配置与复现依据</summary><p>水印消息：<span class="batch-reference">${escapeHTML(b.configuration.message)}</span></p><p class="muted-note">噪声种子不决定水印凭据；重现相同水印需使用保存的运行凭据。扰动只替换单列，columns.npz 保存原始／含水印的扰动列，按原 CSV 行序对齐；其余字段取自绑定的数据文件。整数噪声先取整，结果再裁剪至配置边界，因此实际 RMSE 可与 σ 不同。尚未测试行删除、重排或模型重训练。</p><pre class="watermark-text hash">${escapeHTML(JSON.stringify({configuration:b.configuration,research:b.research,baseline:b.baseline,research_engine:b.research_engine,provenance:b.provenance},null,2))}</pre></details>`;
  renderResearchSelection(b,m);
  $('#research-condition').addEventListener('change',()=>{researchUI.condition=$('#research-condition').value;renderResearchSelection(b,b.metric_schema.find(x=>x.id===researchUI.metric));});
  $('#research-metric').addEventListener('change',()=>{researchUI.metric=$('#research-metric').value;renderResearchSelection(b,b.metric_schema.find(x=>x.id===researchUI.metric));});
}
function renderResearchSelection(b,m){
  const groups=(b.aggregate||[]).filter(g=>g.condition.id===researchUI.condition),scale=m.unit==='fraction'?100:1,unit=scale===100?' (pp)':'';
  const stat=(g,key,s=1)=>researchStat(g.statistics[key],s);
  $('#research-summary').innerHTML=`<table class="batch-comparison"><thead><tr><th>方法 / 步长</th><th>消息 BER ↓</th><th>BER=0 次数 / 完整帧次数</th><th>同扰动原始 ${escapeHTML(m.name)}</th><th>同扰动含水印 ${escapeHTML(m.name)}</th><th>水印增量${unit}</th><th>扰动本身变化${unit}</th><th>总变化${unit}</th><th>增量数据 RMSE</th></tr></thead><tbody>${groups.map(g=>`<tr><td><strong>${g.method} · ${number(g.strength)}</strong><small>完成 ${g.completed}/${g.expected}；失败 ${g.failed}</small></td><td>${stat(g,'payload_ber')}</td><td>${g.ber_zero_count} / ${g.full_message_count}<small>分母均为 ${g.completed} 次已完成评价</small></td><td>${stat(g,'original_'+m.id)}</td><td>${stat(g,'watermarked_'+m.id)}</td><td>${stat(g,'delta_'+m.id,scale)}</td><td>${stat(g,'attack_delta_'+m.id,scale)}</td><td>${stat(g,'total_delta_'+m.id,scale)}</td><td>${stat(g,'incremental_rmse')}</td></tr>`).join('')}</tbody></table>`;
  const difference=v=>v==null?'—':`${v>0?'+':''}${number(v*scale,6)}${unit}`;
  $('#research-trials-table').innerHTML=`<table class="batch-comparison"><thead><tr><th>重复 / 参数</th><th>消息 BER</th><th>实际提取消息</th><th>任务 ${escapeHTML(m.name)}</th><th>水印增量 / 总变化</th><th>产物与对照</th></tr></thead><tbody>${b.variants.map(r=>{
    const c=r.conditions?.find(c=>c.condition_id===researchUI.condition),done=c?.status==='completed',root=`/api/batches/${b.id}/evaluations/${r.index}/${researchUI.condition}`;
    return `<tr data-research-trial="${r.index}"><td>第 ${r.repeat_index} 次 · ${r.method} ${number(r.strength)}<small>${batchStatus(c?.status||r.status)}</small></td>${done?`<td>${number(c.detection.payload_ber,6)}<small>${c.detection.payload_bit_errors} / ${c.detection.payload_bits} 错误位</small></td><td><details class="batch-message"><summary>${c.detection.utf8_valid?'查看提取文本':'无效 UTF-8 · 查看字节'}</summary><pre>${escapeHTML(extractionText(c.detection))}</pre><code class="hash">${escapeHTML(c.detection.payload_hex)}</code></details></td><td>原始 ${number(c.task.original[m.id],6)}<small>含水印 ${number(c.task.watermarked[m.id],6)}</small></td><td>${difference(c.task.delta[m.id])}<small>总变化 ${difference(c.task.total_delta[m.id])}</small></td><td><a class="text-link" href="#result/${r.run_id}">未扰动运行 →</a>${researchUI.condition==='clean'?'':`<small><a href="${root}/report.json" download>扰动报告</a> · <a href="${root}/predictions.csv" download>预测 CSV</a> · <a href="${root}/columns.npz" download>扰动列</a></small>`}<details><summary>负对照与裁剪</summary><small>原始分支消息匹配 BER：${number(c.controls.original.payload_ber,6)}<br>错误凭据 BER：${number(c.controls.wrong_key.payload_ber,6)}<br>裁剪行（原始 / 含水印）：${c.perturbation?`${c.perturbation.original.clipped_rows} / ${c.perturbation.watermarked.clipped_rows}`:'无扰动'}<br>原始数据未嵌入；此 BER 仅为与参考消息比较的负对照。</small></details></td>`:`<td colspan="5">${escapeHTML(c?.error||r.error||'等待评价')}</td>`}</tr>`;
  }).join('')}</tbody></table>`;
  renderResearchChart(groups,m,scale);
}
function renderResearchChart(groups,m,scale){
  const points=groups.filter(g=>g.statistics.payload_ber.mean!=null&&g.statistics['delta_'+m.id].mean!=null).map(g=>({g,x:g.statistics.payload_ber,y:g.statistics['delta_'+m.id]}));
  if(!points.length){$('#research-chart').innerHTML='<p class="empty-state">完成评价后显示 BER 与任务增量。</p>';return;}
  const width=790,height=300,left=90,right=35,top=35,bottom=58;
  let lo=Math.min(0,...points.map(p=>(p.y.mean-(p.y.sd||0))*scale)),hi=Math.max(0,...points.map(p=>(p.y.mean+(p.y.sd||0))*scale));
  const pad=(hi-lo)*0.15||0.01;lo-=pad;hi+=pad;
  const x=v=>left+v*(width-left-right),y=v=>height-bottom-(v-lo)/(hi-lo)*(height-top-bottom);
  let grid='';for(let i=0;i<=4;i++){const a=i/4,b=lo+(hi-lo)*i/4;grid+=`<line x1="${left}" x2="${width-right}" y1="${y(b)}" y2="${y(b)}" stroke="#e5eced"/><text x="${left-8}" y="${y(b)+4}" text-anchor="end">${number(b,4)}</text><text x="${x(a)}" y="${height-bottom+20}" text-anchor="middle">${a}</text>`;}
  const colors=['#087c7d','#5265ac','#be7521','#a34c7c','#44784f','#8a663f','#8e58b2','#417994'];
  const markers=points.map((p,i)=>{const color=colors[(p.g.parameter_index-1)%colors.length],xx=x(p.x.mean),yy=y(p.y.mean*scale),title=`${p.g.method} ${p.g.strength}：BER ${number(p.x.mean,6)}；任务增量 ${number(p.y.mean*scale,6)}；n=${p.y.n}`;
    return `<g fill="${color}" stroke="${color}" tabindex="0" aria-label="${escapeHTML(title)}"><title>${escapeHTML(title)}</title>${p.x.sd!=null?`<line x1="${x(Math.max(0,p.x.mean-p.x.sd))}" x2="${x(Math.min(1,p.x.mean+p.x.sd))}" y1="${yy}" y2="${yy}"/>`:''}${p.y.sd!=null?`<line x1="${xx}" x2="${xx}" y1="${y((p.y.mean-p.y.sd)*scale)}" y2="${y((p.y.mean+p.y.sd)*scale)}"/>`:''}<circle cx="${xx}" cy="${yy}" r="5"/></g>`;
  }).join('');
  $('#research-chart').innerHTML=`<div class="chart-legend">${points.map(p=>`<span style="color:${colors[(p.g.parameter_index-1)%colors.length]}">● ${p.g.method} ${number(p.g.strength)}</span>`).join('')}</div><div class="chart-scroll"><svg viewBox="0 0 ${width} ${height}" role="img" aria-label="消息 BER 与 ${escapeHTML(m.name)} 水印增量，均值及标准差"><text x="${left}" y="18">Δ ${escapeHTML(m.name)}${scale===100?' (pp)':''} · ${m.higher_is_better?'正值表示提高':'负值表示改善'}</text>${grid}<line x1="${left}" x2="${width-right}" y1="${y(0)}" y2="${y(0)}" stroke="#7e929f" stroke-dasharray="4 4"/>${markers}<text x="${width/2}" y="${height-10}" text-anchor="middle">消息 BER（越小越好）；误差棒 ±1 标准差</text></svg></div>`;
}
