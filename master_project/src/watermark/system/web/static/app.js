"use strict";

const $ = (selector) => document.querySelector(selector);
const escapeHTML = (value) => String(value).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const state = {catalog: null, dataset: null, busy: false, uploading: false, report: null,
  step: 1, sourceTab: "upload", runs: [], reports: new Map(), routeRequest: 0,
  comparison: null, capacity: null, capacityLoading: false, capacityError: "", capacityRequest: 0};
let capacityTimer;
const labels = {queued: "等待执行", embedding: "正在嵌入水印", detecting: "正在读取保存文件并检测", training: "正在划分数据并仅用原始训练集拟合模型", evaluating: "正在执行两侧任务评价", reporting: "正在生成联合报告", completed: "运行完成", failed: "执行失败", interrupted: "运行中断", running: "运行中"};
const percent = (value) => value == null ? "未评价" : `${(value * 100).toFixed(2)}%`;
const number = (value, digits = 4) => {
  if (value == null) return "—";
  const numeric = Number(value);
  return numeric !== 0 && Math.abs(numeric) < 10 ** (-digits) ? numeric.toExponential(2) : numeric.toFixed(digits);
};
const pp = (value) => value == null ? "—" : `${value > 0 ? "+" : ""}${(value * 100).toFixed(2)} pp`;
const clock = (value) => new Date(value).toLocaleString("zh-CN", {hour12: false});

async function api(path, options = {}, format = "json") {
  let response, body;
  try {
    response = await fetch(path, options);
    body = format === "blob" && response.ok ? await response.blob() : await response.text();
  } catch (e) {
    throw new Error("请求未完成：无法连接本地服务或连接已中断。请确认服务器上的 DataMark 服务正在运行、SSH 端口转发终端保持开启，然后重试。");
  }
  if (format === "blob" && response.ok) return body;
  let result;
  try {result = JSON.parse(body);} catch (e) {
    throw new Error(`服务返回了无法读取的响应（HTTP ${response.status}）。请检查服务终端后重试。`);
  }
  if (!result || typeof result !== "object") throw new Error(`服务响应格式不正确（HTTP ${response.status}）。请刷新页面后重试。`);
  if (!response.ok) throw new Error(result.error || `请求失败 (${response.status})`);
  return result;
}

function validateUpload(file) {
  const limit = state.catalog?.max_bytes || 8 * 1024 * 1024;
  if (!file.size) throw new Error("所选 CSV 是空文件，请选择含表头和数据行的文件。");
  if (file.size > limit)
    throw new Error(`文件过大：${file.size.toLocaleString()} 字节，当前上限为 ${limit.toLocaleString()} 字节（${limit / 1024 / 1024} MiB）。请先拆分文件，或在服务器调整上传上限。`);
}

function sendFile(path, file, progress = () => {}) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", path);
    xhr.setRequestHeader("Content-Type", "text/csv");
    xhr.responseType = "json";
    xhr.upload.onprogress = e => {if (e.lengthComputable) progress(Math.round(100 * e.loaded / e.total));};
    xhr.onerror = () => reject(new Error("上传连接中断。请确认服务运行且 SSH 转发保持开启，然后重新选择文件。"));
    xhr.onabort = () => reject(new Error("上传已取消，请重新选择文件。"));
    xhr.onload = () => {
      if (!xhr.response) reject(new Error(`服务响应无法读取（HTTP ${xhr.status}），请检查服务终端。`));
      else if (xhr.status < 200 || xhr.status >= 300) reject(new Error(xhr.response.error || `上传失败（HTTP ${xhr.status}）`));
      else resolve(xhr.response);
    };
    xhr.send(file);
  });
}

function error(message) {
  const element = $("#global-error");
  element.textContent = message || "";
  element.hidden = !message;
  if (message) element.scrollIntoView({block: "nearest", behavior: "smooth"});
}

function syncControls() {
  $("#run-button").disabled = state.busy || state.uploading || !!stepProblem(4);
  for (const selector of ["#sample-button", "#csv-file", "#column", "#strength", "#message", "#repetition", "#csv-header", "#csv-encoding", "#csv-delimiter", "#csv-preset", "#task-type", "#label-column", "#id-column", "#test-fraction", "#task-seed", "#preserve-integer", "#lower-bound", "#upper-bound", "#load-dataset", "#dataset-select", "#select-features", "#clear-features", "#method", "#reimport-button", "#end-comparison", "#edit-import"])
    $(selector).disabled = state.busy || state.uploading;
  document.querySelectorAll("#protected-fields input, #feature-fields input").forEach(el => el.disabled = state.busy || state.uploading);
  const method = methodSpec();
  $("#strength").disabled ||= method?.fixed_strength != null;
  $("#preserve-integer").disabled ||= !!method?.integer_only;
  $("#method").disabled ||= $("#task-type").value === "shopper";
  if (state.comparison) {
    for (const selector of ["#task-type", "#label-column", "#id-column", "#test-fraction", "#task-seed", "#select-features", "#clear-features"])
      $(selector).disabled = true;
    document.querySelectorAll("#feature-fields input").forEach(el => el.disabled = true);
  }
  syncBatchControls();
  renderWorkflow();
  $("#run-button").innerHTML = state.busy ? '<span class="spinning">正在执行评价…</span>' : (batchMode() ? '开始批量实验 →' : '开始嵌入与评价 <span aria-hidden="true">→</span>');
}

function messageProblem() {
  const text = $("#message").value;
  const bytes = new TextEncoder().encode(text).length;
  if (!text.trim()) return "请输入水印消息。";
  if (bytes > (state.catalog?.watermark.max_payload_bytes || 4096)) return "消息超过系统允许的 UTF-8 字节上限。";
  if (state.capacity && bytes > state.capacity.max_payload_bytes)
    return `消息需要 ${bytes} 字节，当前最多容纳 ${state.capacity.max_payload_bytes} 字节。可缩短消息、增加数据行或选择不重复编码。`;
  return "";
}

function renderCapacity() {
  const text = $("#message").value, bytes = new TextEncoder().encode(text).length;
  const overhead = state.catalog?.watermark.overhead_bytes || 7;
  const bits = (bytes + overhead) * 8 * Number($("#repetition").value);
  $("#message-length").textContent = `${Array.from(text).length} 个字符 · ${bytes} 个 UTF-8 字节 · 支持中文与符号`;
  const issue = messageProblem();
  $("#capacity-info").classList.toggle("negative", !!issue || !!state.capacityError);
  $("#capacity-info").textContent = state.capacityLoading ? "正在计算当前字段与步长的容量…" :
    issue || state.capacityError || (state.capacity ?
      `${batchMode() ? '按本批最小容量，最多容纳' : '当前最多容纳'} ${state.capacity.max_payload_bytes} 个 UTF-8 字节（${state.capacity.carrier_cells.toLocaleString()} 个载体）。` : "上传数据后显示可容纳长度。");
  $("#task-validation").textContent = taskProblem();
  syncControls();
}

function refreshCapacity() {
  clearTimeout(capacityTimer);
  const request = ++state.capacityRequest;
  state.capacity = null;
  state.capacityError = "";
  state.capacityLoading = !!state.dataset;
  renderCapacity();
  if (!state.dataset) return;
  capacityTimer = setTimeout(async () => {
    try {
      const bodies = batchCapacityConfigurations();
      const capacities = await Promise.all(bodies.map(body => api("/api/capacity", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)})));
      const result = capacities.reduce((a,b)=>b.max_payload_bytes<a.max_payload_bytes?b:a);
      if (request === state.capacityRequest) state.capacity = result;
    } catch (e) {
      if (request === state.capacityRequest) state.capacityError = e.message;
    } finally {
      if (request === state.capacityRequest) {state.capacityLoading = false; renderCapacity();}
    }
  }, 150);
}

function configuration() {
  const base = {dataset_id: state.dataset?.id, column: $("#column").value, strength: Number($("#strength").value),
    message: $("#message").value, repetition: Number($("#repetition").value)};
  if (!state.dataset?.fields) return base;
  const taskId = $("#task-type").value;
  if (taskId === "shopper") return {...base, task: {id: "shopper"}};
  return {...base, method: $("#method").value, ...(state.comparison ? {evaluation_run_id: state.comparison.id} : {}), label_column: $("#label-column").value || null, id_column: $("#id-column").value || null,
    protected_columns: [...document.querySelectorAll("#protected-fields input:checked")].map(el => el.value),
    preserve_integer: $("#preserve-integer").checked,
    bounds: ["#lower-bound", "#upper-bound"].map(s => $(s).value === "" ? null : Number($(s).value)),
    task: taskId === "none" ? {id: "none"} : {id: taskId, label: $("#label-column").value,
      features: [...document.querySelectorAll("#feature-fields input:checked")].map(el => el.value),
      seed: Number($("#task-seed").value), test_fraction: Number($("#test-fraction").value)}};
}

function taskProblem() {
  if (!state.dataset || taskSpec()?.configuration !== "numeric_holdout") return "";
  if (!$("#label-column").value) return "请选择标签／目标列。";
  if ($("#label-column").value === $("#id-column").value) return "标签与 ID 列不能相同。";
  if (!document.querySelector("#feature-fields input:checked")) return "请选择至少一个可用数值特征。";
  const target = state.dataset.fields.find(f => f.name === $("#label-column").value);
  if (taskSpec()?.kind === "regression" && (!target || !["integer", "number"].includes(target.kind) || target.missing || target.nonfinite))
    return "回归目标需为无缺失的有限数值，请检查目标列。";
  const seed = Number($("#task-seed").value);
  if (!Number.isInteger(seed) || seed < 0 || seed > 4294967295) return "请填写有效的整数随机种子。";
  return "";
}

function taskSpec() {return state.catalog?.tasks?.find(t => t.id === $("#task-type").value);}
function methodSpec() {return state.catalog?.methods?.find(m => m.id === $("#method").value);}
function renderMethod() {
  const spec = methodSpec();
  $("#method-description").textContent = spec?.description || "";
  renderColumnOptions();
  if (spec?.fixed_strength != null) $("#strength").value = spec.fixed_strength;
  if (spec?.integer_only) $("#preserve-integer").checked = true;
  refreshCapacity();
}

function renderFeatures(reset = false) {
  const selected = new Set([...document.querySelectorAll("#feature-fields input:checked")].map(el => el.value));
  const options = (state.dataset?.fields || []).filter(f => ["integer", "number"].includes(f.kind) && !f.missing && !f.nonfinite &&
    ![$("#label-column").value, $("#id-column").value].includes(f.name));
  $("#feature-search").value = "";
  $("#feature-fields").innerHTML = options.map(f => `<label><input type="checkbox" value="${escapeHTML(f.name)}" ${reset || selected.has(f.name) ? "checked" : ""}><span>${escapeHTML(f.name)}</span></label>`).join("") || '<p class="muted-note">没有可用数值特征</p>';
}

function configureColumn() {
  const field = state.dataset?.fields?.find(f => f.name === $("#column").value);
  const shopper = $("#task-type").value === "shopper";
  $("#preserve-integer").checked = !shopper && field?.kind === "integer";
  $("#strength").value = shopper ? 10 : field?.kind === "integer" ? 1 :
    Math.max(0.000001, Math.min(1000000, Number(((field?.maximum - field?.minimum || 1) / 1000).toPrecision(3))));
  if (methodSpec()?.fixed_strength != null) $("#strength").value = methodSpec().fixed_strength;
  if (methodSpec()?.integer_only) $("#preserve-integer").checked = true;
  $("#lower-bound").value = $("#upper-bound").value = "";
}

function renderColumnOptions(reset = false) {
  const previous = $("#column").value;
  const protectedNames = new Set(configuration().protected_columns || []);
  const options = $("#task-type").value === "shopper" ? state.catalog.editable_columns :
    (state.dataset?.fields || []).filter(f => ["integer", "number"].includes(f.kind) && (!methodSpec()?.integer_only || f.kind === "integer") && !f.binary && !f.missing && !f.nonfinite &&
      !protectedNames.has(f.name) && ![$("#label-column").value, $("#id-column").value].includes(f.name)).map(f => f.name);
  $("#column").innerHTML = options.map(name => `<option value="${escapeHTML(name)}">${escapeHTML(name)}</option>`).join("");
  if (!reset && options.includes(previous)) $("#column").value = previous;
  else if ($("#task-type").value === "shopper") $("#column").value = state.catalog.default_column;
  $("#column-hint").textContent = options.length ? "只修改所选数值列，标签、ID 与保护列保持原值。" :
    "没有可用载体：请检查表头设置、字段类型、缺失值、保护列和所选方法的整数要求。可修改导入设置后重新解析。";
  if (reset || previous !== $("#column").value) configureColumn();
}

function renderTask(reset = false) {
  const task = $("#task-type").value;
  $("#classification-config").hidden = taskSpec()?.configuration !== "numeric_holdout";
  if (task === "shopper") $("#method").value = "QIM";
  $("#method-description").textContent = methodSpec()?.description || "";
  $("#task-protocol").textContent = taskSpec()?.kind === "regression" ?
    "只用原始训练集拟合标准化与 Ridge 回归；相同特征组不跨划分。MAE、RMSE 越小越好，R² 越大越好；测试目标为常数时 R² 不定义。" :
    "只用原始训练集拟合标准化与 Ridge 分类；相同特征组不跨划分。报告 Accuracy、Macro-F1；AUROC 仅用于二分类。";
  $("#numeric-options").hidden = task === "shopper" || !state.dataset?.fields;
  $("#task-description").textContent = task === "shopper" ? "复用已登记的电商分类模型与预处理，本次不训练；输入需保持电商字段含义与单位。" :
    task === "none" ? "只执行水印嵌入、提取与 BER／数据扰动评价，不生成下游任务结论。" :
    "先用原始训练集拟合模型，再比较原始／含水印测试集。该模式评价输入扰动，不评价含水印训练集的训练影响。";
  renderColumnOptions();
  renderFeatures(reset);
  refreshCapacity();
}

function showDataset(info) {
  $('#research-enabled').checked=false;
  $('#experiment-mode').value='single';
  state.dataset = info;
  state.comparison = null;
  $("#comparison-config").hidden = true;
  $("#method").value = "QIM";
  $("#reimport-button").hidden = !info.fields;
  $("#edit-import").hidden = !info.fields;
  $("#feature-config").open = false;
  $("#parse-warning").hidden = !info.warnings?.length;
  $("#parse-warning").textContent = (info.warnings || []).map(w => w.message).join(" ");
  for (const [key, selector] of Object.entries({header: "#csv-header", encoding: "#csv-encoding", delimiter: "#csv-delimiter", preset: "#csv-preset"}))
    if (info.import_options) $(selector).value = info.import_options[key];
  $("#upload-title").textContent = info.filename;
  const previewCols = info.columns.slice(0, 6);
  const warning = Object.keys(info.unknown_category_counts || {}).length
    ? `<p class="muted-note">存在未在训练集中出现的类别，沿用冻结模型的全零编码：${escapeHTML(JSON.stringify(info.unknown_category_counts))}</p>` : "";
  $("#dataset-summary").innerHTML = `<div class="dataset-info"><strong>${escapeHTML(info.filename)}</strong><span>${info.rows.toLocaleString()} 行 · ${info.columns.length} 列 · ${info.fields ? "可配置字段" : info.has_labels ? "含标签" : "无标签"}</span></div>${warning}<details class="schema"><summary>预览前 5 行（前 6 列）</summary><div class="dataset-preview"><table><thead><tr>${previewCols.map(v => `<th>${escapeHTML(v)}</th>`).join("")}</tr></thead><tbody>${info.preview.map(row => `<tr>${row.slice(0, 6).map(v => `<td>${escapeHTML(v)}</td>`).join("")}</tr>`).join("")}</tbody></table></div></details>`;
  $("#dataset-summary").hidden = false;
  $("#run-status").textContent = "数据已就绪。配置水印与字段用途，再选择是否执行下游评价。";
  $("#field-config").hidden = !info.fields;
  $("#task-type").innerHTML = (state.catalog.tasks || []).filter(t =>
    info.fields ? t.id !== "shopper" || info.shopper_compatible : t.id === "shopper")
    .map(t => `<option value="${escapeHTML(t.id)}">${escapeHTML(t.name)}</option>`).join("");
  if (info.shopper_compatible) $("#task-type").value = "shopper";
  if (info.fields) {
    const names = info.columns;
    const choices = '<option value="">不指定</option>' + names.map(n => `<option value="${escapeHTML(n)}">${escapeHTML(n)}</option>`).join("");
    $("#label-column").innerHTML = $("#id-column").innerHTML = choices;
    $("#label-column").value = names.find(n => /^(target|label|cover_type|class|标签)$/i.test(n)) || "";
    $("#id-column").value = names.find(n => /^(id|row_id|row_ids|编号)$/i.test(n)) || "";
    $("#protected-fields").innerHTML = info.fields.map(f => `<label><input type="checkbox" value="${escapeHTML(f.name)}" ${f.binary || f.kind === "text" ? "checked" : ""}><span>${escapeHTML(f.name)} <small>${f.kind === "text" ? "文本" : f.kind === "integer" ? "整数" : "数值"} · 缺失 ${f.missing}${f.nonfinite ? ` · 非有限 ${f.nonfinite}` : ""}</small></span></label>`).join("");
    $("#schema-columns").textContent = `共 ${info.rows.toLocaleString()} 行、${names.length} 列。原文件 ${(info.source_bytes / 1024 / 1024).toFixed(2)} MiB；导入解析 ${number(info.import_seconds, 2)} 秒。`;
  }
  updateSteps("upload");
  renderTask(true);
  configureColumn();
  refreshCapacity();
}

async function waitForImport(info) {
  while (["queued", "parsing"].includes(info.status)) {
    $("#import-progress").value = info.progress;
    $("#import-status").textContent = `文件已传送，后台解析 ${info.progress}%；可关闭页面，稍后从已上传的数据中载入。`;
    await new Promise(resolve => setTimeout(resolve, 500));
    info = await api(`/api/datasets/${info.id}`);
  }
  if (info.status === "failed") throw new Error(info.error || "解析失败");
  $("#import-progress").value = 100;
  $("#import-status").textContent = "导入完成，可配置字段与任务。";
  return info;
}

async function refreshDatasets() {
  if (!state.catalog?.generic_csv) return;
  const datasets = await api("/api/datasets");
  const previous = state.dataset?.id || $("#dataset-select").value;
  $("#dataset-select").innerHTML = datasets.map(d => `<option value="${d.id}">${escapeHTML(d.filename)} · ${d.status === "failed" ? "解析失败" : ["queued", "parsing"].includes(d.status) ? "解析中" : `${d.rows.toLocaleString()} 行`}</option>`).join("");
  if (!datasets.length) $('#dataset-select').innerHTML = '<option value="">暂无已上传数据，请选择上传 CSV</option>';
  if (datasets.some(d => d.id === previous)) $("#dataset-select").value = previous;
  if (!state.datasetsInitialized) {state.datasetsInitialized=true; if (!state.sourceChosen) sourceTab(datasets.length ? 'library' : 'upload', false);}
}

async function upload(file, filename, importOptions = null) {
  if (state.busy || state.uploading) return;
  error("");
  state.uploading = true;
  syncControls();
  $("#run-status").textContent = "正在上传并检查 CSV…";
  try {
    validateUpload(file);
    $("#import-progress").hidden = false;
    const params = new URLSearchParams({filename, ...(importOptions || {
      header: $("#csv-header").value, encoding: $("#csv-encoding").value,
      delimiter: $("#csv-delimiter").value, preset: $("#csv-preset").value})});
    const pending = await sendFile(`/api/datasets?${params}`, file, percent => {
      $("#import-progress").value = percent;
      $("#import-status").textContent = `正在上传 ${percent}% · ${(file.size / 1024 / 1024).toFixed(2)} MiB`;
    });
    showDataset(await waitForImport(pending));
    goStep(1, true, false);
    $("#result-section").hidden = true;
  } catch (e) {
    error(e.message);
    $("#import-status").textContent = e.message;
    $("#run-status").textContent = state.dataset ? `上传未成功，当前仍选择「${state.dataset.filename}」。` : "上传未成功，请按上方提示处理后重新选择文件。";
  } finally {
    state.uploading = false;
    syncControls();
    refreshDatasets().catch(e => error(e.message));
  }
}

function sourceTab(name, chosen = true) {
  if (chosen) state.sourceChosen = true;
  state.sourceTab = name;
  for (const tab of document.querySelectorAll('[data-source]')) {
    const active = tab.dataset.source === name;
    tab.setAttribute('aria-selected', String(active));
    tab.tabIndex = active ? 0 : -1;
  }
  $('#source-library').hidden = name !== 'library';
  $('#source-upload').hidden = name !== 'upload';
}

function stepProblem(step) {
  if (step === 1) return !state.dataset ? '先上传 CSV，或载入一份已上传的数据。' : '';
  if (step === 2) {
    if (!$('#column').value) return '没有可用嵌入字段，请检查解析设置与保护列。';
    return batchProblem(2) || messageProblem() || state.capacityError || (!state.capacity ? (state.capacityLoading ? '正在计算水印容量…' : '请检查水印配置。') : '');
  }
  if (step === 3) return batchProblem(3) || taskProblem();
  return [1, 2, 3].map(stepProblem).find(Boolean) || '';
}

function goStep(step, force = false, focus = true) {
  if (!force && (state.busy || state.uploading)) return;
  if (!force) {
    const blocked = Array.from({length:step - 1}, (_,i) => i + 1).find(n => stepProblem(n));
    if (blocked) {error(stepProblem(blocked)); step = blocked;}
  }
  state.step = step;
  if(step === 4 && !state.busy){$('#run-status').textContent='';$('#progress-track').hidden=true;}
  document.querySelectorAll('[data-panel]').forEach(p => p.hidden = Number(p.dataset.panel) !== step);
  renderWorkflow();
  if (focus) $('#step-title-' + step).focus({preventScroll:true});
}

function renderWorkflow() {
  const step = state.step, blocked = state.busy || state.uploading;
  for (const button of document.querySelectorAll('[data-wizard-step]')) {
    const n = Number(button.dataset.wizardStep);
    if (n === step) button.setAttribute('aria-current','step'); else button.removeAttribute('aria-current');
    button.classList.toggle('complete', n < step && !stepProblem(n));
    button.disabled = blocked || (n > step && Array.from({length:n - 1}, (_,i)=>i+1).some(i=>stepProblem(i)));
  }
  $('#wizard-back').hidden = step === 1;
  $('#wizard-back').disabled = blocked;
  $('#wizard-next').hidden = step === 4;
  const prerequisite = Array.from({length:Math.min(step,3)}, (_,i)=>i+1).map(stepProblem).find(Boolean) || '';
  $('#wizard-next').disabled = blocked || !!prerequisite;
  $('#wizard-next').textContent = ['','下一步：配置水印 →','下一步：配置任务 →','下一步：确认运行 →'][step] || '';
  $('#run-button').hidden = step !== 4;
  $('#wizard-feedback').textContent = state.busy ? '实验正在执行，可在实验记录中查看进度。' : state.uploading ? '正在读取数据，请稍候…' : prerequisite;
  const c = configuration(), selected = c.task?.features?.length || 0;
  $('#feature-count').textContent = `已选 ${selected} 个`;
  $('#split-summary').textContent = `测试集 ${Number($('#test-fraction').value)*100}% · 种子 ${$('#task-seed').value}`;
  const taskName = taskSpec()?.name || '待配置';
  $('#draft-summary').innerHTML = `<div class="draft-item"><small>数据</small><strong>${escapeHTML(state.dataset?.filename || '尚未选择')}</strong><p>${state.dataset ? `${state.dataset.rows.toLocaleString()} 行 · ${state.dataset.columns.length} 列` : '支持上传或复用文件'}</p></div><div class="draft-item"><small>水印</small><strong>${state.dataset ? `${escapeHTML(c.method || 'QIM')} · ${escapeHTML(c.column || '待选字段')}` : '尚未配置'}</strong><p>${state.dataset ? `步长 ${number(c.strength)} · ${new TextEncoder().encode(c.message).length} 字节` : '选择数据后配置水印'}</p></div><div class="draft-item"><small>下游任务</small><strong>${escapeHTML(state.dataset ? taskName : '尚未配置')}</strong>${selected ? `<p>${selected} 个特征 · 测试集 ${Number($('#test-fraction').value)*100}%</p>` : ''}</div>`;
  if (batchMode()) $('#draft-summary').insertAdjacentHTML('beforeend', `<div class="draft-item"><small>批量参数</small><strong>${escapeHTML($('#batch-strengths').value)}${$('#batch-lsb').checked?' ＋ LSB':''}</strong></div>`);
  if (step === 4) renderConfirmation();
}

function renderConfirmation() {
  if (!state.dataset) {$('#confirmation-summary').innerHTML = '<p class="muted-note">正在查看已提交的实验。具体配置将在结果中显示。</p>'; return;}
  const c = configuration();
  const section = (title, step, rows) => `<section class="confirmation-group"><header><h3>${title}</h3><button class="text-button" type="button" data-edit-step="${step}" ${state.busy ? 'disabled' : ''}>修改</button></header><dl>${rows.map(([key,value])=>`<dt>${key}</dt><dd>${value}</dd>`).join('')}</dl></section>`;
  const taskRows = [['评价方式',escapeHTML(taskSpec()?.name || '仅水印')]];
  if (c.task?.features) taskRows.push(['标签／目标',escapeHTML(c.task.label)],['任务特征',`${c.task.features.length} 个`],['训练与测试',state.comparison ? `复用 ${state.comparison.id.slice(0,8)} 的模型与划分` : `原始训练集拟合 · 测试集 ${c.task.test_fraction*100}% · 种子 ${c.task.seed}`]);
  const bounds = (c.bounds || [null,null]).map(v=>v == null ? '不限' : v).join(' ～ ');
  $('#confirmation-summary').innerHTML = section('数据',1,[['文件',escapeHTML(state.dataset.filename)],['规模',`${state.dataset.rows.toLocaleString()} 行 · ${state.dataset.columns.length} 列`]]) +
    section('水印',2,[['方法与字段',`${batchMode() ? 'QIM 参数扫描' + ($('#batch-lsb').checked ? ' ＋ LSB' : '') : escapeHTML(c.method || 'QIM')} · ${escapeHTML(c.column)}`],['消息',`<pre>${escapeHTML(c.message)}</pre>`],['参数',`${batchMode() ? '批量步长见下方' : '步长 '+number(c.strength)} · ${c.repetition} 次编码${c.preserve_integer ? ' · 保持整数' : ''}`],['数值边界',escapeHTML(bounds)]]) + section('下游任务',3,taskRows);
  if (batchMode()) $('#confirmation-summary').insertAdjacentHTML('beforeend', batchConfirmation());
  $('#confirmation-summary').querySelectorAll('[data-edit-step]').forEach(b=>b.addEventListener('click',()=>goStep(Number(b.dataset.editStep))));
}

function filterFeatures() {
  const q = $('#feature-search').value.trim().toLowerCase();
  for (const label of document.querySelectorAll('#feature-fields label')) label.hidden = !label.textContent.toLowerCase().includes(q);
}

function updateSteps(stage) {
  // Execution progress is separate from the configuration steps.
  if (stage === "upload") renderWorkflow();
}

async function monitor(run) {
  state.busy = true;
  goStep(4, true, false);
  syncControls();
  $("#progress-track").hidden = false;
  $("#result-section").hidden = true;
  try {
    for (;;) {
      const current = await api(`/api/runs/${run.id}`);
      $("#run-status").textContent = `${labels[current.stage] || current.stage} · ${current.id.slice(0, 8)}`;
      $("#progress-bar").style.width = `${current.progress}%`;
      updateSteps(current.stage);
      if (current.status === "failed") throw new Error(current.error || "运行失败");
      if (current.status === "completed") {
        renderReport(await api(`/api/runs/${run.id}/report`));
        await refreshHistory();
        break;
      }
      await new Promise(resolve => setTimeout(resolve, 500));
    }
  } catch (e) {
    error(e.message);
    $("#run-status").textContent = "执行或连接未完成，可在运行记录中查看状态并重放配置。";
  } finally {
    state.busy = false;
    syncControls();
  }
}

async function startRun(body) {
  if (state.busy || state.uploading) return;
  error("");
  state.busy = true;
  syncControls();
  $("#result-section").hidden = true;
  try {
    const run = await api("/api/runs", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
    location.hash = "workspace";
    goStep(4, true, false);
    await monitor(run);
  } catch (e) {
    error(e.message);
  } finally {
    state.busy = false;
    syncControls();
  }
}

function downloadLink(id, file, title, primary = false) {
  return `<a class="button ${primary ? "primary" : "secondary"}" href="/api/runs/${id}/files/${file}" download>${title} ↓</a>`;
}

function extractionText(result) {
  if (typeof result?.payload_ber !== "number") return "旧记录未保存提取文本；可在文件核验中重新提取。";
  return result.utf8_valid ? result.extracted_text : "提取字节不是有效 UTF-8，无法显示为文本。";
}

function detectionDetails(detection) {
  const cases = [['watermarked','含水印 / 正确凭据'],['original','原始文件 / 正确凭据'],['wrong_key','含水印 / 错误凭据']];
  const rows = cases.filter(([key])=>detection[key]).map(([key,title])=>{
    const d=detection[key], measured=typeof d.payload_ber==='number';
    return `<tr><td>${title}</td><td>${measured ? `${d.payload_bit_errors} / ${d.payload_bits}`:'未记录'}</td><td>${measured?number(d.payload_ber,6):'未记录'}</td><td>${measured?number(d.coded_ber,6):'未记录'}</td><td>${d.crc_pass?'通过':'未通过'}</td><td><details><summary>文本与字节</summary><pre class="watermark-text">${escapeHTML(extractionText(d))}</pre><code class="hash">${escapeHTML(d.payload_hex||'未记录')}</code></details></td></tr>`;
  }).join('');
  return `<div class="table-scroll"><table class="watermark-table"><thead><tr><th>检测条件</th><th>错误位 / 消息位</th><th>消息 BER</th><th>编码位 BER</th><th>CRC16</th><th>提取内容</th></tr></thead><tbody>${rows}</tbody></table></div><p class="muted-note">消息 BER 按原消息的 UTF-8 比特计算，不含帧头、CRC 和重复位。参考消息仅在提取完成后用于计算 BER；CRC 为辅助校验。</p>`;
}

function watermarkPanel(detection, reference, details=true) {
  const d=detection.watermarked, measured=typeof d.payload_ber==='number';
  return `<section class="card watermark-card"><div class="card-heading"><h2>水印提取</h2><span class="tag teal">${measured ? `BER ${number(d.payload_ber,6)}` : '旧版记录'}</span></div><h3>实际提取消息</h3><pre class="watermark-text extracted-message">${escapeHTML(extractionText(d))}</pre><div class="extraction-summary"><span>${measured?`${d.payload_bit_errors} 错误位 / ${d.payload_bits} 消息位`:'可通过文件核验重新提取'}</span><span>UTF-8</span></div><div class="reference-line">原始水印消息</div><pre class="watermark-text reference-message">${escapeHTML(reference)}</pre>${details?`<details class="disclosure"><summary>检测详情与字节</summary>${detectionDetails(detection)}</details>`:''}</section>`;
}

function metricSchema(report) {
  return report.task.metric_schema || [
    {id:'accuracy',name:'Accuracy',unit:'fraction',higher_is_better:true},
    {id:'macro_f1',name:'Macro-F1',unit:'fraction',higher_is_better:true},
    {id:'auroc',name:'AUROC',unit:'fraction',higher_is_better:true}];
}

async function reuseEvaluation(report) {await restoreConfiguration(report,true);}

async function restoreConfiguration(report, compare=false) {
  if(state.busy || state.uploading)return;
  state.uploading=true;syncControls();error('');
  try {
    const info=await api(`/api/datasets/${report.dataset.id}`),c=report.configuration;
    showDataset(info);
    if(info.fields){
      if('label_column' in c)$('#label-column').value=c.label_column || ''; 
      if('id_column' in c)$('#id-column').value=c.id_column || ''; 
      if(c.protected_columns)document.querySelectorAll('#protected-fields input').forEach(el=>el.checked=c.protected_columns.includes(el.value));
      $('#task-type').value=c.task?.id || 'shopper';
    }
    $('#method').value=c.method || 'QIM';
    renderTask(true);
    $('#column').value=c.column;configureColumn();
    $('#strength').value=c.strength;
    if(typeof c.preserve_integer==='boolean')$('#preserve-integer').checked=c.preserve_integer;
    $('#message').value=c.message;
    $('#repetition').value=c.repetition || 3;
    $('#lower-bound').value=c.bounds?.[0] ?? '';
    $('#upper-bound').value=c.bounds?.[1] ?? '';
    if(c.task?.features){
      $('#task-seed').value=c.task.seed;$('#test-fraction').value=c.task.test_fraction;
      document.querySelectorAll('#feature-fields input').forEach(el=>el.checked=c.task.features.includes(el.value));
    }
    if(compare){
      state.comparison=report;$('#comparison-config').hidden=false;
      $('#comparison-description').textContent=`参照 ${report.id.slice(0,8)}（${c.method}）。数据、任务特征、模型与测试划分固定，可调整水印方法与参数。`;
    }
    location.hash='workspace';goStep(2,true,false);refreshCapacity();
  } catch(e){error(e.message);}
  finally {state.uploading=false;syncControls();}
}

function comparisonPanel(report) {
  if(!report.comparison)return '';
  const ref=report.comparison,schema=metricSchema(report);
  const sides=[{id:ref.run_id,method:ref.method,column:ref.column,strength:ref.strength,ber:ref.payload_ber,distortion:ref.distortion_rmse,values:ref.watermarked},
    {id:report.id,method:report.configuration.method,column:report.configuration.column,strength:report.configuration.strength,ber:report.detection.watermarked.payload_ber,distortion:report.distortion.rmse,values:report.task.watermarked}];
  return `<section class="card" id="cross-method-panel"><div class="card-heading"><h2>两次运行比较</h2><span class="tag teal">同一模型与测试集</span></div><div class="table-scroll"><table><thead><tr><th>方法 / 配置</th><th>消息 BER ↓</th><th>数据 RMSE ↓</th>${schema.map(m=>`<th>${escapeHTML(m.name)} ${m.higher_is_better?'↑':'↓'}</th>`).join('')}</tr></thead><tbody>${sides.map(r=>`<tr><td><strong>${escapeHTML(r.method)}</strong><br><span class="hash">${r.id.slice(0,8)} · ${escapeHTML(r.column)} · 步长 ${number(r.strength)}</span></td><td>${number(r.ber,6)}</td><td>${number(r.distortion)}</td>${schema.map(m=>`<td>${number(r.values?.[m.id],6)}</td>`).join('')}</tr>`).join('')}</tbody></table></div><p class="muted-note">任务指标均来自含水印测试数据；两次运行的水印方法、字段与参数可不同。</p></section>`;
}

function downloadMenu(report) {
  const titles={'watermarked.csv':'含水印 CSV','original.csv':'规范化原始 CSV','source.csv':'上传原文件','report.html':'完整报告 HTML','report.json':'结构化报告 JSON','metrics.csv':'任务指标 CSV','watermark_metrics.csv':'水印指标 CSV','predictions.csv':'测试行预测','extracted_watermark.txt':'提取消息 TXT','extracted_watermark.bin':'提取字节','verification.json':'核验参数','model.npz':'任务模型','split.json':'训练／测试划分说明','train_rows.npy':'训练行索引','test_rows.npy':'测试行索引','carrier_rows.npy':'水印位置'};
  const groups=[['报告与指标',['report.html','report.json','metrics.csv','watermark_metrics.csv','predictions.csv']],['消息与数据',['extracted_watermark.txt','extracted_watermark.bin','source.csv','original.csv']],['模型与复现',['model.npz','split.json','train_rows.npy','test_rows.npy','carrier_rows.npy','verification.json']]];
  return `<details class="download-menu" id="result-downloads"><summary class="button secondary">下载与导出 ▾</summary><div class="download-list">${groups.map(([title,files])=>`<h3>${title}</h3>${files.filter(f=>report.downloads.includes(f)).map(f=>downloadLink(report.id,f,titles[f])).join('')}`).join('')}</div></details>`;
}

function renderReport(report, navigate=true) {
  state.report=report;state.reports.set(report.id,report);
  const t=report.task,d=report.detection,c=report.configuration,n=t.evaluation_rows??report.dataset.rows;
  const noTask=t.status==='not_requested',regression=t.kind==='regression',schema=metricSchema(report),primary=schema[0];
  const change=primary?t.delta?.[primary.id]:null;
  const taskTitle=noTask?'下游任务':regression?'回归任务对照':'分类任务对照';
  const taskNote=noTask?'本次未配置下游任务。':t.split?
    `${t.training_rows.toLocaleString()} 行原始训练数据 · ${n.toLocaleString()} 行共同测试数据${report.model.trained_in_this_run?'':' · 复用已有模型'}`:
    '两侧使用同一电商冻结模型和预处理。';
  const metricRows=schema.map(m=>`<tr><td>${escapeHTML(m.name)} ${m.higher_is_better?'↑':'↓'}</td><td>${number(t.original?.[m.id],6)}</td><td>${number(t.watermarked?.[m.id],6)}</td><td class="${t.delta?.[m.id]*(m.higher_is_better?1:-1)<0?'negative':''}">${number(t.delta?.[m.id])}</td></tr>`).join('');
  const cards=[
    ['消息误码率 · BER',typeof d.watermarked.payload_ber==='number'?number(d.watermarked.payload_ber,6):'未记录',`${d.watermarked.payload_bit_errors??'—'} 错误位 / ${d.watermarked.payload_bits??'—'} 消息位`,d.watermarked.payload_ber===0?'good':''],
    [`${primary?.name||'任务指标'} 变化`,change==null?'未评价':primary.unit==='fraction'?pp(change):number(change),t.watermarked&&primary?`含水印 ${number(t.watermarked[primary.id])} · ${primary.higher_is_better?'越大越好':'越小越好'}`:'未配置任务或没有真实标签',change*(primary?.higher_is_better?1:-1)<0?'negative':''],
    ['数据扰动 · RMSE',number(report.distortion.rmse),`最大绝对改变量 ${number(report.distortion.max_abs)}`,''],
    ['其他字段与标签',report.distortion.protected_columns_unchanged?'保持原值':'发生变化',`总耗时 ${number(report.timings.total_seconds,2)} 秒`,report.distortion.protected_columns_unchanged?'good':'negative']];
  const metricNote=noTask?'仅评价水印提取与数据扰动。':regression?'MAE、RMSE 越小越好，单位与目标一致；R² 越大越好，未定义时显示 —。':'Accuracy、Macro-F1 越大越好。AUROC 仅在满足条件的二分类中提供。';
  $('#result-section').innerHTML=`<div class="result-heading"><div><a class="text-link" href="#history">← 实验记录</a><h1>实验结果</h1><p>${escapeHTML(report.dataset.filename)} · ${escapeHTML(c.method||'QIM')} · ${escapeHTML(c.column)} · 步长 ${number(c.strength)} · ${report.id.slice(0,8)}</p></div><div class="result-actions">${t.split?'<button id="reuse-evaluation" class="button primary" type="button">比较其他方法</button>':''}${downloadLink(report.id,'watermarked.csv','含水印 CSV')}${downloadMenu(report)}</div></div>
    <div class="metrics-grid">${cards.map(([label,value,caption,cls])=>`<div class="metric"><div class="label">${label}</div><div class="value ${cls}">${value}</div><div class="caption">${caption}</div></div>`).join('')}</div>
    <div class="result-grid">${watermarkPanel(d,c.message,false)}<section class="card"><div class="card-heading"><h2>${taskTitle}</h2><span class="tag">${noTask?'未配置':'同一模型'}</span></div><p class="muted-note">${escapeHTML(taskNote)}</p>${noTask?'':`<div class="table-scroll"><table class="metric-table"><thead><tr><th>指标</th><th>原始</th><th>含水印</th><th>差值</th></tr></thead><tbody>${metricRows}</tbody></table></div>`}<p class="muted-note">${metricNote}</p>${noTask?'':`<p class="muted-note">差值 = 含水印 − 原始。${regression?`预测值平均改变量 ${number(t.score_mae,6)}`:`预测类别变化 ${t.prediction_changed_count} / ${n.toLocaleString()} 行`}。</p>`}</section></div>
    ${comparisonPanel(report)}
    <details class="card result-details" id="detection-details"><summary>检测详情 <span class="muted-note">原始文件、错误凭据、CRC 与编码位 BER</span></summary>${detectionDetails(d)}</details>
    <details class="card result-details" id="experiment-details"><summary>实验详情 <span class="muted-note">配置、数据变化、模型与划分</span></summary><div class="checks"><div><span>水印载体范围</span><b>${report.distortion.carrier_rows} / ${report.dataset.rows} 行</b></div><div><span>整数精度</span><b>${report.distortion.integer_preserved==null?'未约束':report.distortion.integer_preserved?'保持整数':'发生变化'}</b></div><div><span>任务评分行数</span><b>${noTask?'未评价':n.toLocaleString()}</b></div><div><span>模型使用水印列</span><b>${noTask?'未评价':t.watermark_feature_used===false?'未使用':t.split?'已使用':'按冻结模型配置'}</b></div></div><p class="hash">成品 SHA-256：${escapeHTML(report.artifact_sha256)}<br>模型 SHA-256：${escapeHTML(report.model.model_sha256||'未使用模型')}</p><details class="disclosure"><summary>完整参数与评价记录</summary><pre class="watermark-text hash">${escapeHTML(JSON.stringify({configuration:c,model:report.model,task:t,distortion:report.distortion,timings:report.timings},null,2))}</pre></details><div class="inline-actions"><button id="reuse-configuration" class="text-button" type="button">复用配置创建实验</button><a href="#workspace" class="text-link">返回当前配置</a></div></details>`;
  $('#reuse-evaluation')?.addEventListener('click',()=>reuseEvaluation(report));
  $('#reuse-configuration').addEventListener('click',()=>restoreConfiguration(report));
  $('#result-section').dataset.runId=report.id;
  $('#result-section').hidden=false;$('#result-empty').hidden=true;
  if(navigate){location.hash=`result/${report.id}`;route();}
}

async function refreshHistory() {
  const runs=await api('/api/runs');state.runs=runs;
  $('#history-count').textContent=runs.length;
  const completed=runs.filter(r=>r.status==='completed'),previous=$('#verify-run').value;
  $('#verify-run').innerHTML=completed.length?completed.map(r=>`<option value="${r.id}">${escapeHTML(r.filename)} · ${r.id.slice(0,8)} · 步长 ${r.strength}</option>`).join(''):'<option value="">请先完成一次实验</option>';
  if(completed.some(r=>r.id===previous))$('#verify-run').value=previous;
  const pending=runs.slice(0,50).filter(r=>r.status==='completed'&&!state.reports.has(r.id));
  const fetched=await Promise.allSettled(pending.map(r=>api(`/api/runs/${r.id}/report`)));
  fetched.forEach((r,i)=>{if(r.status==='fulfilled')state.reports.set(pending[i].id,r.value);});
  renderHistory();
}

function renderHistory() {
  if(!state.runs.length){$('#history-list').innerHTML='<div class="empty-state"><h2>还没有实验记录</h2><p>上传一份数据，开始第一次水印与任务评价。</p><a class="button secondary" href="#workspace">创建实验 →</a></div>';return;}
  const query=$('#history-search').value.trim().toLowerCase(),status=$('#history-status').value;
  const recent=state.runs.slice(0,50).filter(r=>{
    const report=state.reports.get(r.id);
    const matches=[r.filename,r.id,report?.configuration.method,report?.model.name].join(' ').toLowerCase().includes(query);
    return matches&&(status==='all'||status==='failed'&&['failed','interrupted'].includes(r.status)||status==='running'&&['queued','running'].includes(r.status)||status===r.status);
  });
  $('#history-list').innerHTML=`<div class="history-table-wrap"><table class="history-table"><thead><tr><th>数据 / 实验</th><th>方法 / 任务</th><th>状态</th><th>消息 BER</th><th>任务指标变化</th><th>操作</th></tr></thead><tbody>${recent.map(r=>{
    const report=state.reports.get(r.id),primary=report&&metricSchema(report)[0],change=primary?report.task.delta?.[primary.id]:null;
    const task=report?report.task.status==='not_requested'?'仅水印':report.task.kind==='regression'?'回归':'分类':'—';
    return `<tr><td><strong class="history-name">${escapeHTML(r.filename)}</strong><small>${clock(r.created_at)} · ${r.id.slice(0,8)}</small>${r.error?`<p class="history-error">${escapeHTML(r.error)}</p>`:''}</td><td>${escapeHTML(report?.configuration.method||'—')} · ${task}<small>${escapeHTML(r.column)} · 步长 ${r.strength}</small></td><td><span class="pill ${r.status}">${labels[r.status]||r.status}</span></td><td>${report?number(report.detection.watermarked.payload_ber,6):'—'}</td><td>${change==null?'未评价':`${escapeHTML(primary.name)}<br>${primary.unit==='fraction'?pp(change):number(change)}`}</td><td><div class="history-actions">${r.status==='completed'?`<a class="text-link" data-report="${r.id}" href="#result/${r.id}">查看结果</a>`:''}${report?.task.split?`<button class="text-button" data-compare="${r.id}" type="button">比较方法</button>`:''}${['completed','failed','interrupted'].includes(r.status)?`<details><summary class="text-link">更多</summary><div>${report?`<button class="text-button" data-reuse="${r.id}" type="button">复用配置</button><br>`:''}<button class="text-button" data-replay="${r.id}" type="button" title="立即按保存的配置执行一次">${report&&!report.configuration.watermark?'按新版配置运行':'重放配置'}</button></div></details>`:`<button class="text-button" data-monitor="${r.id}" type="button">查看进度</button>`}</div></td></tr>`;
  }).join('')||'<tr><td colspan="6">没有符合条件的实验。</td></tr>'}</tbody></table></div><p class="comparison-note">显示最近 50 次实验中的 ${recent.length} 条。比较方法时会固定同一数据、模型与测试划分。</p>`;
  $('#history-list').querySelectorAll('[data-compare]').forEach(b=>b.addEventListener('click',()=>reuseEvaluation(state.reports.get(b.dataset.compare))));
  $('#history-list').querySelectorAll('[data-reuse]').forEach(b=>b.addEventListener('click',()=>restoreConfiguration(state.reports.get(b.dataset.reuse))));
  $('#history-list').querySelectorAll('[data-replay]').forEach(b=>b.addEventListener('click',()=>{
    const previous=state.reports.get(b.dataset.replay);
    if(previous&&!previous.configuration.watermark){const c=previous.configuration;startRun({dataset_id:c.dataset_id,column:c.column,strength:c.strength,message:c.message,repetition:3});}
    else startRun({source_run_id:b.dataset.replay});
  }));
  $('#history-list').querySelectorAll('[data-monitor]').forEach(b=>b.addEventListener('click',()=>{
    if(state.busy){error('当前正在跟踪一次运行，请等待完成后再查看其他进度。');return;}
    location.hash='workspace';monitor({id:b.dataset.monitor});
  }));
}

async function route() {
  const request=++state.routeRequest,[requested,id]=location.hash.slice(1).split('/');
  const name=['workspace','history','verify','result','batches','batch','selection','purpose'].includes(requested)?requested:'workspace';
  stopBatchPolling();
  stopPurposePolling();
  document.querySelectorAll('.view').forEach(view=>view.hidden=view.id!==`view-${name}`);
  document.querySelectorAll('[data-view]').forEach(link=>link.classList.toggle('active',link.dataset.view===(name==='result'?'history':name==='batch'?'batches':name)));
  $('#page-title').textContent={workspace:'创建实验',history:'实验记录',verify:'文件核验',result:'实验结果',batches:'批量实验',batch:'联合对比结果',selection:'用途筛选',purpose:'用途实验'}[name];
  window.scrollTo({top:0,behavior:'instant'});
  try {
    if(name==='purpose'){await openPurpose(id,request);}
    else if(name==='selection'){await openSelection(id,request);}
    else if(name==='batch'){await openBatch(id,request);}
    else if(name==='batches'){await refreshBatches();}
    else if(name==='result'){
      $('#result-section').hidden=true;$('#result-empty').hidden=false;
      if(!id)return;
      if(!/^[a-f0-9]{32}$/.test(id))throw new Error('实验编号无效，请从实验记录重新选择。');
      $('#result-empty').textContent='正在读取实验结果…';
      const report=state.reports.get(id)||await api(`/api/runs/${id}/report`);
      if(request!==state.routeRequest)return;
      renderReport(report,false);
    } else if(state.catalog&&['history','verify'].includes(name))await refreshHistory();
  }catch(e){
    if(request!==state.routeRequest)return;
    error(e.message);
    if(name==='result')$('#result-empty').innerHTML='<h2>暂时无法读取结果</h2><p>请检查连接或从实验记录重新选择。</p><a class="button secondary" href="#history">返回实验记录</a>';
  }
}

async function initialize() {
  route();
  try {
    const catalog = await api("/api/catalog");
    state.catalog = catalog;
    $("#upload-limits").textContent = `UTF-8 / GB18030 · 最多 ${catalog.max_rows.toLocaleString()} 行 · ${catalog.max_bytes / 1024 / 1024} MiB`;
    $("#column").innerHTML = catalog.editable_columns.map(name => `<option value="${escapeHTML(name)}">${escapeHTML(name)}</option>`).join("");
    $("#column").value = catalog.default_column;
    $("#strength").value = catalog.default_strength;
    $("#message").value = catalog.watermark.default_message;
    $("#repetition").value = catalog.watermark.default_repetition;
    refreshCapacity();
    $("#schema-columns").innerHTML = [...catalog.numeric_columns, ...catalog.protected_columns].map(name => `<span class="column-chip">${escapeHTML(name)}</span>`).join("");
    $("#method").innerHTML = (catalog.methods || [{id: "QIM", name: "QIM"}]).map(m => `<option value="${escapeHTML(m.id)}">${escapeHTML(m.name)}</option>`).join("");
    await refreshHistory();
    await refreshDatasets();
    renderWorkflow();
  } catch (e) {error(`服务初始化失败：${e.message}`);}
}

$("#csv-file").addEventListener("change", async event => {
  const input = event.target, file = input.files[0];
  if (file) await upload(file, file.name);
  input.value = ""; // Allow selecting the same file again after a failed request.
});
const drop = $("#drop-zone");
drop.addEventListener("dragover", event => {event.preventDefault(); drop.classList.add("dragover");});
drop.addEventListener("dragleave", () => drop.classList.remove("dragover"));
drop.addEventListener("drop", event => {event.preventDefault(); drop.classList.remove("dragover"); const file = event.dataTransfer.files[0]; if (file) upload(file, file.name);});
$("#sample-button").addEventListener("click", async () => {
  try {
    await upload(await api("/api/sample.csv", {}, "blob"), "online_shoppers_sample.csv", {header: "yes", encoding: "utf-8-sig", delimiter: ",", preset: ""});
  } catch (e) {error(e.message);}
});
$("#run-button").addEventListener("click", () => {
  if (!state.dataset) return;
  if (stepProblem(4)) {error(stepProblem(4)); return;}
  if (batchMode()) startBatch(); else startRun(configuration());
});
$("#refresh-history").addEventListener("click", () => refreshHistory().catch(e => error(e.message)));
$("#verify-button").addEventListener("click", async () => {
  const id = $("#verify-run").value, file = $("#verify-file").files[0];
  if (!id || !file) {error("请选择已完成的运行和待核验 CSV。"); return;}
  error("");
  $("#verify-button").disabled = true;
  $("#verify-result").textContent = "正在读取文件并执行检测…";
  try {
    validateUpload(file);
    const result = await sendFile(`/api/runs/${id}/detect`, file, progress => {
      $("#verify-result").textContent = progress === 100 ? "上传完成，正在从文件提取水印…" : `正在上传核验文件 ${progress}%`;
    });
    $("#verify-result").innerHTML = `<div class="notice info"><strong>水印提取完成</strong><br>与该运行导出文件${result.same_artifact ? "字节完全一致" : "字节不同"}。本次未执行下游任务评价。</div>${watermarkPanel({watermarked: result.detection}, result.detection.reference_message)}<p class="hash">文件 SHA-256：${result.input_sha256}</p>`;
  } catch (e) {$("#verify-result").textContent = e.message;}
  finally {$("#verify-button").disabled = false;}
});
$("#message").addEventListener("input", renderCapacity);
$("#column").addEventListener("change", () => {configureColumn(); refreshCapacity();});
$("#strength").addEventListener("input", refreshCapacity);
$("#repetition").addEventListener("change", refreshCapacity);
$("#task-type").addEventListener("change", () => {
  const previous = $("#column").value;
  renderTask(true);
  if (previous !== $("#column").value) {goStep(2, true); error("任务配置改变了可用嵌入字段，请确认水印配置后继续。");}
});
for (const selector of ["#label-column", "#id-column"]) $(selector).addEventListener("change", () => {
  const previous = $("#column").value;
  renderColumnOptions(); renderFeatures(); refreshCapacity();
  if (previous !== $("#column").value) {goStep(2, true); error("目标或 ID 设置改变了嵌入字段，请重新确认水印配置。");}
});
$("#protected-fields").addEventListener("change", () => {renderColumnOptions(); refreshCapacity();});
$("#feature-fields").addEventListener("change", renderCapacity);
for (const selector of ["#preserve-integer", "#lower-bound", "#upper-bound"]) $(selector).addEventListener("input", refreshCapacity);
$("#task-seed").addEventListener("input", renderCapacity);
$("#select-features").addEventListener("click", () => {renderFeatures(true); renderCapacity();});
$("#clear-features").addEventListener("click", () => {
  document.querySelectorAll("#feature-fields input").forEach(el => el.checked = false); renderCapacity();
});
$("#csv-preset").addEventListener("change", () => {if ($("#csv-preset").value === "forest") $("#csv-header").value = "no";});
$("#load-dataset").addEventListener("click", async () => {
  const id = $("#dataset-select").value;
  if (!id || state.busy || state.uploading) return;
  state.uploading = true; syncControls(); error("");
  try {
    const info = await api(`/api/datasets/${id}`);
    showDataset(await waitForImport(info));
    goStep(1, true, false);
    $("#result-section").hidden = true;
  } catch (e) {error(e.message);}
  finally {state.uploading = false; syncControls();}
});
$("#method").addEventListener("change", renderMethod);
$("#end-comparison").addEventListener("click", () => {
  state.comparison = null; $("#comparison-config").hidden = true; syncControls();
});
$("#reimport-button").addEventListener("click", async () => {
  if (!state.dataset || state.busy || state.uploading) return;
  state.uploading = true; syncControls(); error("");
  try {
    const pending = await api(`/api/datasets/${state.dataset.id}/reimport`, {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({header: $("#csv-header").value, encoding: $("#csv-encoding").value, delimiter: $("#csv-delimiter").value, preset: $("#csv-preset").value})});
    $("#import-progress").hidden = false;
    showDataset(await waitForImport(pending));
    goStep(1, true, false);
    $("#result-section").hidden = true;
    await refreshDatasets();
  } catch (e) {error(e.message);}
  finally {state.uploading = false; syncControls();}
});
document.querySelectorAll('[data-wizard-step]').forEach(b => b.addEventListener('click', () => goStep(Number(b.dataset.wizardStep))));
$('#wizard-back').addEventListener('click',()=>goStep(state.step-1));
$('#wizard-next').addEventListener('click',()=>goStep(state.step+1));
for (const tab of document.querySelectorAll('[data-source]')) {
  tab.addEventListener('click',()=>sourceTab(tab.dataset.source));
  tab.addEventListener('keydown',event=>{
    if (['ArrowLeft','ArrowRight'].includes(event.key)) {event.preventDefault(); sourceTab(tab.dataset.source === 'upload' ? 'library' : 'upload'); document.querySelector('[data-source][aria-selected="true"]').focus();}
  });
}
$('#edit-import').addEventListener('click',()=>{sourceTab('upload'); $('#csv-header').focus();});
$('#feature-search').addEventListener('input',filterFeatures);
$('#test-fraction').addEventListener('change',renderWorkflow);
$('#history-search').addEventListener('input',renderHistory);
$('#history-status').addEventListener('change',renderHistory);
document.addEventListener('click', event=>{
  const menu=$('#result-downloads');
  if(menu?.open&&!menu.contains(event.target))menu.open=false;
});
document.addEventListener('keydown', event=>{
  const menu=$('#result-downloads');
  if(event.key==='Escape'&&menu?.open){menu.open=false;menu.querySelector('summary').focus();}
});
window.addEventListener("hashchange", route);
initializeBatches();
initializeSelection();
initializePurpose();
initialize();
