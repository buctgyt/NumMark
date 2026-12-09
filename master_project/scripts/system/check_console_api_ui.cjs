/* End-to-end registration/preflight checks. Synthetic input only, no watermark calls. */
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'/tmp/datamark-browser/node_modules/playwright');
const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve(__dirname,'../..'),out=path.resolve(process.env.CONSOLE_CHECK_OUTPUT||path.join(root,'reports/system_maintenance/console_api_v2'));
const base=process.env.CONSOLE_API_URL||'http://127.0.0.1:5188';
if(!['127.0.0.1','localhost'].includes(new URL(base).hostname))throw Error('Local service only');
(async()=>{
 await fs.mkdir(out,{recursive:true});const b=await chromium.launch({headless:true,args:['--no-sandbox']});const page=await b.newPage({viewport:{width:1440,height:1050}});const errors=[],requests=[],checks=[];
 page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error'&&!m.text().includes('422'))errors.push(m.text())});page.on('request',r=>requests.push({url:r.url(),method:r.method()}));
 const nav=async(name)=>{await page.getByRole('navigation').getByRole('button',{name:new RegExp(name)}).click();await page.getByRole('heading',{name,exact:true}).waitFor()};
 const shot=async(name)=>{await page.evaluate(()=>scrollTo({top:0,behavior:'instant'}));assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));await page.screenshot({path:path.join(out,name),fullPage:true})};
 const getPlan=async()=>{const id=await page.getByTestId('plan-id').innerText();return (await page.request.get(base+'/api/console/v1/plans/'+id)).json()};
 try{
  await page.goto(base+'/#new/data');await page.getByRole('button',{name:'上传并登记 CSV',exact:true}).waitFor();
  const csv='id,a,b,c,target\n'+Array.from({length:128},(_,i)=>`${i+1},${(i/10+1).toFixed(2)},${(i/20+2).toFixed(2)},${100+i},${i%2}`).join('\n')+'\n';
  await fs.writeFile(path.join(out,'软件联调示例_非研究数据.csv'),csv);
  await page.getByLabel('登记 CSV 文件',{exact:true}).setInputFiles({name:'软件联调示例_非研究数据.csv',mimeType:'text/csv',buffer:Buffer.from(csv)});
  await page.getByLabel('c 修改权限',{exact:true}).waitFor();assert.equal(await page.getByLabel('a 修改权限',{exact:true}).inputValue(),'unknown');checks.push('upload registers original CSV; permissions initially unconfirmed');
  await page.getByRole('button',{name:'全部设为禁止修改',exact:true}).click();
  await page.getByLabel('id 字段角色',{exact:true}).selectOption('id');await page.getByLabel('a 字段角色',{exact:true}).selectOption('coordinate');await page.getByLabel('b 字段角色',{exact:true}).selectOption('coordinate');await page.getByLabel('target 字段角色',{exact:true}).selectOption('target');
  await page.getByLabel('c 修改权限',{exact:true}).selectOption('allow');await page.getByLabel('c 单值预算',{exact:true}).fill('2');await page.getByLabel('纳入 HGW',{exact:true}).check();
  await shot('01_data_constraints.png');
  await page.getByRole('button',{name:'保存需求并生成候选',exact:true}).click();await page.getByRole('heading',{name:'方法前置检查',exact:true}).waitFor();
  const p1=await getPlan();assert.equal(p1.candidates.filter(c=>c.status==='pending_trial').length,3);assert(p1.candidates.every(c=>!c.field||c.field==='c'));assert.equal(p1.candidates.find(c=>c.method==='HGW').status,'not_integrated');assert(p1.candidates.every(c=>c.metrics===null));checks.push('protected a,b,id,target never used as carriers; QIM 1/2 and LSB 1 pending; QIM 5 budget-blocked; HGW unintegrated');
  await shot('02_method_preflight.png');await page.getByRole('button',{name:'查看候选参数',exact:true}).click();await page.getByRole('heading',{name:'候选参数清单',exact:true}).waitFor();
  assert.equal(await page.locator('.candidate-table tbody tr').count(),3);assert((await page.locator('.candidate-table').innerText()).includes('未测量'));assert.equal(await page.locator('.line-chart').count(),0);checks.push('parameter page displays planned points and reasons, no fake metrics or gain curve');await shot('03_candidate_parameters.png');
  assert.equal((await getPlan()).id,p1.id);await page.reload();await page.getByRole('heading',{name:'候选参数清单',exact:true}).waitFor();assert.equal((await getPlan()).id,p1.id);checks.push('all pages and reload use same persisted plan');
  await nav('数据与需求');await page.getByLabel('c 单值预算',{exact:true}).fill('1');await nav('参数比较');assert(await page.getByRole('heading',{name:'请先保存需求，重新检查候选',exact:true}).isVisible());assert.equal(await page.locator('.candidate-table').count(),0);checks.push('changed requirements immediately invalidate previous candidates');
  await nav('数据与需求');await page.getByRole('button',{name:'保存需求并生成候选',exact:true}).click();await page.getByRole('heading',{name:'方法前置检查',exact:true}).waitFor();const p2=await getPlan();assert.equal(p2.revision,p1.revision+1);assert.equal(p2.spec.parent_plan_id,p1.id);assert.equal(p2.candidates.filter(c=>c.status==='pending_trial').length,2);assert.deepEqual(await (await page.request.get(base+'/api/console/v1/plans/'+p1.id)).json(),p1);checks.push('new revision changes candidate list while preserving old record');
  await page.getByLabel('已保存方案版本',{exact:true}).selectOption(p1.id);await page.waitForFunction(id=>document.querySelector('[data-testid="plan-id"]')?.textContent===id,p1.id);assert.equal((await getPlan()).candidates.filter(c=>c.status==='pending_trial').length,3);checks.push('saved version can be restored from backend');
  const dl=page.waitForEvent('download');await page.getByRole('button',{name:'导出已保存方案',exact:true}).click();await(await dl).saveAs(path.join(out,'exported-candidate-plan.json'));const exported=JSON.parse(await fs.readFile(path.join(out,'exported-candidate-plan.json'),'utf8'));assert.equal(exported.id,p1.id);assert.equal(exported.experiments_run,0);checks.push('export downloads exact server record, not frontend reconstruction');
  await nav('数据与需求');await page.getByLabel('a 修改权限',{exact:true}).selectOption('allow');await page.getByLabel('a 单值预算',{exact:true}).fill('1');await page.getByRole('button',{name:'保存需求并生成候选',exact:true}).click();await page.getByRole('heading',{name:'方法前置检查',exact:true}).waitFor();const conflict=await getPlan();assert(!conflict.candidates.some(c=>c.status==='pending_trial'));assert(conflict.global_checks.some(c=>c.code==='protected_role'));checks.push('role/permission conflict is rejected by backend checks');await shot('04_role_conflict.png');
  await page.getByLabel('已保存方案版本',{exact:true}).selectOption(p2.id);await page.waitForFunction(id=>document.querySelector('[data-testid="plan-id"]')?.textContent===id,p2.id);
  await page.setViewportSize({width:390,height:844});for(const [name,file] of [['数据与需求','mobile_data.png'],['方法选择','mobile_methods.png'],['参数比较','mobile_parameters.png']]){await nav(name);await shot(file)}checks.push('three pages fit a 390px viewport');
  await nav('数据与需求');await page.getByLabel('登记 CSV 文件',{exact:true}).setInputFiles({name:'bad.csv',mimeType:'text/csv',buffer:Buffer.from('a,a\n1,2\n')});await page.getByRole('alert').waitFor();assert((await page.getByRole('alert').innerText()).includes('字段名重复'));checks.push('invalid CSV returns visible backend error');
  assert.deepEqual(errors,[]);assert(!requests.some(r=>/\/run|\/execute|\/embed/.test(r.url)));assert(requests.every(r=>new URL(r.url).origin===new URL(base).origin));checks.push('no browser errors, external requests or experiment calls');
  await fs.writeFile(path.join(out,'browser-acceptance.json'),JSON.stringify({status:'passed',checked_at:new Date().toISOString(),checks,errors,plan_ids:[p1.id,p2.id,conflict.id],dataset_id:p1.dataset.id,experiments_run:0},null,2)+'\n');console.log(JSON.stringify({status:'passed',checks:checks.length,output:out}));
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exit(1)});
