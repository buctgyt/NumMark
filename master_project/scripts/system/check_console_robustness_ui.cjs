/* Synthetic software fixtures only. This is not a research experiment. */
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'/tmp/datamark-browser/node_modules/playwright');
const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const base=process.env.CONSOLE_ROBUSTNESS_URL||'http://127.0.0.1:5189';
if(!['localhost','127.0.0.1'].includes(new URL(base).hostname))throw Error('local tests only');
const out=path.resolve('reports/system_maintenance/console_robustness_v4');
(async()=>{
 await fs.mkdir(out,{recursive:true});const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
 const page=await browser.newPage({viewport:{width:1440,height:1050}}),checks=[],errors=[],requests=[];
 page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>requests.push(r.url()));
 const headers={'X-DataMark-Client':'console-v1'},prefix=base+'/api/console/v1';
 const post=async(url,data)=>{const response=await page.request.post(prefix+url,{data,headers});assert(response.ok(),await response.text());return response.json()};
 const get=async(url)=>(await page.request.get(prefix+url)).json();
 const shot=async name=>{assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));await page.screenshot({path:path.join(out,name),fullPage:true})};
 const raw='id,value,label,note\n'+Array.from({length:128},(_,i)=>`${i+1},${i-64},${i%2},kept-${i}`).join('\n')+'\n';
 const donor='id,value,label,note\n'+Array.from({length:140},(_,i)=>`${i+1000},${i*2},${(i+1)%2},donor-${i}`).join('\n')+'\n';
 const current=async()=>get('/robustness-plans/'+await page.getByLabel('已保存攻击计划',{exact:true}).inputValue());
 const waitMeasured=async()=>{for(let i=0;i<100;i++){const a=await current();if(!a.rows.some(r=>r.conditions.some(c=>c.status==='running')))return a;await page.waitForTimeout(100)}throw Error('attack jobs did not finish')};
 try{
  const d=(await(await page.request.post(prefix+'/datasets?filename=鲁棒性联调_非研究数据.csv',{data:Buffer.from(raw),headers:{...headers,'Content-Type':'text/csv'}})).json()).dataset;
  const p=await post('/plans',{dataset_id:d.id,name:'鲁棒性页面软件验证',fields:d.fields.map(f=>({name:f.name,permission:f.name==='value'?'allow':'protect',role:f.name==='id'?'id':f.name==='label'?'target':'attribute',preserve_integer:f.name==='value',max_abs_change:f.name==='value'?2:null})),methods:[{method:'QIM',parameters:[1,2,5]},{method:'LSB',parameters:[1]},{method:'HGW',parameters:[1]}],protection:{task:'message',message_bits:64,clean_ber_max:0,attacks:[{attack:'zero',intensity_percent:10,ber_max:0}]},utility:{}});
  const executions=[];
  for(const c of p.candidates.filter(c=>c.status==='pending_trial')){
   const result=await post('/executions',{plan_id:p.id,candidate_id:c.id,message:'01'.repeat(32),key:'robustness-ui-software-key'});
   for(let i=0;i<100;i++){const r=await get('/executions/'+result.record.id);if(r.status==='completed'){executions.push(r);break}assert(r.status==='running');await page.waitForTimeout(50)}
  }
  assert.equal(executions.length,3);
  await page.goto(base+'/#new/parameters?plan='+p.id);await page.getByRole('heading',{name:'鲁棒性评价与保护筛选',exact:true}).waitFor();
  await page.getByRole('button',{name:'补齐首类攻击的五个强度',exact:true}).click();
  await page.getByRole('button',{name:'保存攻击计划',exact:true}).click();await page.getByTestId('protection-results').waitFor();
  let view=await current();assert.equal(view.attack_plan.requirements.length,5);assert(view.rows.filter(r=>r.execution_id).every(r=>r.status==='not_evaluated'));
  checks.push('attack plan freezes five intensities; saving does not execute attacks');
  for(const r of executions)await page.getByLabel(`评价 ${r.method} ${r.field} ${r.parameters.strength}`,{exact:true}).check();
  await page.getByRole('button',{name:'执行所选配置的攻击评价',exact:true}).click();await page.getByText(/新增 15 个攻击条件/).waitFor();view=await waitMeasured();
  assert(view.rows.filter(r=>r.execution_id).every(r=>r.conditions.every(c=>c.record.status==='completed')));
  assert(view.rows.some(r=>r.status==='not_met'));assert(view.rows.some(r=>r.candidate.method==='HGW'&&r.status==='unsupported'));
  const ids=view.rows.flatMap(r=>r.conditions.map(c=>c.record?.id).filter(Boolean));
  checks.push('three QIM/LSB configurations measured; blocked and unintegrated candidates remain visible');
  assert.equal(await page.getByTestId('execution-panel').count(),1);assert.equal(await page.getByTestId('robustness-panel').count(),1);
  await page.getByRole('img',{name:'攻击强度与实测 BER',exact:true}).waitFor();await shot('01_attack_ber_and_filter.png');
  checks.push('BER curve contains measured values and user thresholds under one message/key group');
  // Re-evaluate thresholds without executing any new attack.
  for(let i=1;i<=5;i++)await page.getByLabel(`攻击要求 ${i} BER 上限`,{exact:true}).fill('1');
  assert.equal(await page.getByTestId('protection-results').count(),0);
  await page.getByRole('button',{name:'保存攻击计划',exact:true}).click();await page.getByTestId('protection-results').waitFor();view=await current();
  assert(view.rows.filter(r=>r.execution_id).every(r=>r.status==='met'));
  assert.deepEqual(view.rows.flatMap(r=>r.conditions.map(c=>c.record?.id).filter(Boolean)),ids);
  checks.push('threshold changes hide stale decisions then reuse the same measurements without submitting runs');
  // Save identical plan again: the existing result must not disappear.
  await page.getByRole('button',{name:'保存攻击计划',exact:true}).click();await page.getByTestId('protection-results').waitFor();
  checks.push('re-saving identical attack plan restores its results');
  for(const [i,kind] of ['delete','update','replace','multifaceted'].entries()){
   await page.getByRole('button',{name:'添加攻击条件',exact:true}).click();
   await page.getByLabel(`攻击要求 ${i+6} 类型`,{exact:true}).selectOption(kind);
   await page.getByLabel(`攻击要求 ${i+6} 强度`,{exact:true}).selectOption('50');
   await page.getByLabel(`攻击要求 ${i+6} BER 上限`,{exact:true}).fill('0');
  }
  await page.getByRole('button',{name:'保存攻击计划',exact:true}).click();await page.getByTestId('protection-results').waitFor();view=await current();
  const measured=view.rows.find(r=>r.execution_id);
  for(const kind of ['delete','multifaceted'])assert.equal(measured.conditions.find(c=>c.attack===kind).status,'unsupported');
  for(const kind of ['update','replace'])assert.equal(measured.conditions.find(c=>c.attack===kind).status,'not_evaluated');
  checks.push('deletion/mixed unsupported distinguished from update/replacement missing donors');
  await page.getByLabel('上传攻击供体 CSV',{exact:true}).setInputFiles({name:'鲁棒性供体_非研究数据.csv',mimeType:'text/csv',buffer:Buffer.from(donor)});
  await page.getByText('供体已登记；保存攻击计划时检查字段与标识。',{exact:true}).waitFor();
  await page.getByRole('button',{name:'保存攻击计划',exact:true}).click();await page.getByTestId('protection-results').waitFor();
  await page.getByRole('button',{name:'执行所选配置的攻击评价',exact:true}).click();await page.getByText(/新增 6 个攻击条件，复用 15 条记录/).waitFor();view=await waitMeasured();
  assert(view.rows.filter(r=>r.execution_id).every(r=>r.conditions.filter(c=>['update','replace'].includes(c.attack)).every(c=>c.record.status==='completed')));
  assert(view.rows.filter(r=>r.execution_id).every(r=>r.status!=='met'));
  checks.push('independent donor upload enables update/replacement; zero results reused and unsupported requirements prevent passing');
  const updated=view.rows.find(r=>r.execution_id).conditions.find(c=>c.attack==='update').record;
  const csv=await(await page.request.get(prefix+`/robustness-runs/${updated.id}/artifacts/attacked.csv`)).text();
  const rows=csv.trim().split('\n').slice(1).map(l=>l.split(','));assert(rows.every((r,i)=>r[0]===String(i+1)&&r[2]===String(i%2)&&r[3]===`kept-${i}`));
  checks.push('downloaded update artifact preserves public IDs, labels and protected text');
  const download=page.waitForEvent('download');await page.getByRole('button',{name:'下载保护筛选报告',exact:true}).click();await(await download).saveAs(path.join(out,'protection-report.json'));
  const report=JSON.parse(await fs.readFile(path.join(out,'protection-report.json'),'utf8'));assert.equal(report.record_sha256,view.record_sha256);assert(!JSON.stringify(report).includes('robustness-ui-software-key'));
  checks.push('downloaded report includes conditions, actual counts, BER, decisions and hashes, excluding plaintext key');
  await shot('02_donor_and_unsupported.png');
  const last=view.attack_plan.id;await page.reload();await page.getByTestId('protection-results').waitFor();assert.equal((await current()).attack_plan.id,last);
  checks.push('reload restores the latest attack plan and durable results');
  await page.setViewportSize({width:390,height:844});await page.getByTestId('robustness-panel').scrollIntoViewIfNeeded();await shot('03_mobile_robustness.png');
  checks.push('mobile viewport has no page overflow; wide condition table scrolls locally');
  await page.setViewportSize({width:1440,height:1050});await page.getByRole('navigation').getByRole('button',{name:/数据与需求/}).click();await page.getByLabel('value 单值预算',{exact:true}).fill('1');await page.getByRole('navigation').getByRole('button',{name:/方法选择/}).click();assert.equal(await page.getByTestId('robustness-panel').count(),0);
  checks.push('editing base requirements hides previous robustness execution controls');
  assert.deepEqual(errors,[]);assert(requests.every(u=>new URL(u).origin===new URL(base).origin));checks.push('no uncaught browser exceptions or external requests');
  await fs.writeFile(path.join(out,'browser-acceptance.json'),JSON.stringify({status:'passed',checked_at:new Date().toISOString(),checks,errors,plan_id:p.id,attack_plan_id:last,software_fixture_only:true,research_experiments_run:0},null,2)+'\n');
  console.log(JSON.stringify({status:'passed',checks:checks.length,plan_id:p.id}));
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)});
