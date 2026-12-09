/* UI acceptance only: reads historical evidence; never calls a watermark runner. */
const {chromium}=require(process.env.PLAYWRIGHT_MODULE || '/tmp/datamark-browser/node_modules/playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const root=path.resolve(__dirname,'../..');
const output=path.resolve(process.env.CONSOLE_CHECK_OUTPUT||path.join(root,'reports/system_maintenance/console_prototype_v1'));
const base=process.env.CONSOLE_URL||'http://127.0.0.1:5178';
if(!['127.0.0.1','localhost'].includes(new URL(base).hostname))throw Error('Only local prototype URLs are allowed');
(async()=>{
 await fs.mkdir(output,{recursive:true});
 const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
 const page=await browser.newPage({viewport:{width:1440,height:1050},deviceScaleFactor:1});
 const pageErrors=[],checks=[];
 page.on('pageerror',e=>pageErrors.push(e.message));
 page.on('console',msg=>{if(msg.type()==='error')pageErrors.push(msg.text())});
 const recordedRequests=[];page.on('request',r=>recordedRequests.push({url:r.url(),method:r.method()}));
 const nav=async(name)=>{await page.getByRole('navigation').getByRole('button',{name:new RegExp(name)}).click();await page.getByRole('heading',{name,exact:true}).waitFor()};
 const noOverflow=async()=>assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
 const snapshot=async(name)=>{await noOverflow();await page.screenshot({path:path.join(output,name),fullPage:true})};
 try{
  await page.goto(base+'/#data');await page.getByRole('heading',{name:'数据与需求',exact:true}).waitFor();
  await snapshot('01_data.png');
  await page.getByRole('button',{name:'查看方法比较',exact:true}).click();
  assert.equal(await page.locator('.method-table tbody tr').count(),4);
  const qim=page.locator('.method-table tbody tr').filter({has:page.getByRole('button',{name:'QIM',exact:true})});
  assert((await qim.innerText()).includes('4 组已测 · 2 组可行'));
  assert((await page.locator('.method-table').innerText()).includes('HGW'));
  await snapshot('02_methods.png');checks.push('OISST: 4 methods retained in table; exactly two QIM configurations feasible at default limits');
  await page.getByRole('button',{name:'查看 HGW 依据',exact:true}).click();assert((await page.locator('.check-list').innerText()).includes('14.982639%'));checks.push('rejection shows actual HGW BER and threshold');
  await page.getByRole('button',{name:'可选',exact:true}).click();assert.equal(await page.locator('.method-table tbody tr').count(),1);await page.getByRole('button',{name:'全部方法',exact:true}).click();
  await page.getByRole('button',{name:'查看 QIM 依据',exact:true}).click();
  await page.getByRole('button',{name:'查看参数比较',exact:true}).click();
  assert((await page.locator('.finding').innerText()).includes('当前可行参数：1、2'));assert((await page.locator('.finding').innerText()).includes('平均 BER 不变'));
  await snapshot('03_parameters.png');
  await page.getByRole('button',{name:'总 NRMSE，参数 5',exact:false}).click();assert((await page.locator('.selected-parameter').innerText()).includes('strength = 5'));checks.push('linked charts/table select a measured parameter and report no BER gain');
  await page.getByLabel('参数比较方法',{exact:true}).selectOption('HGW');assert((await page.locator('.empty-state').innerText()).includes('只有一组配置'));checks.push('one parameter does not imply a parameter trend');
  await nav('数据与需求');await page.getByLabel('攻击类型',{exact:true}).selectOption('delete');await nav('方法选择');
  assert((await page.locator('.method-table').innerText()).includes('接口不支持'));assert((await page.locator('.stat-accent').innerText()).includes('0'));
  await snapshot('04_no_feasible.png');checks.push('deletion: no feasible method; unsupported interfaces distinguished from measured failures');
  await nav('数据与需求');await page.getByRole('button',{name:'恢复示例',exact:true}).click();await page.getByLabel('NRMSE 上限',{exact:true}).fill('');await page.getByLabel('用途阈值',{exact:true}).fill('');await nav('方法选择');assert((await qim.innerText()).includes('4 组已测 · 4 组可行'));checks.push('optional utility limits can be cleared; protection-only filtering preserves 4 QIM configurations');
  await nav('数据与需求');await page.getByRole('button',{name:'恢复示例',exact:true}).click();await page.getByLabel('sst 修改权限',{exact:true}).selectOption('protect');await nav('方法选择');assert(await page.getByRole('heading',{name:'当前条件下没有可复用的结果',exact:true}).isVisible());assert.equal(await page.locator('.method-table').count(),0);await nav('参数比较');assert.equal(await page.locator('.line-chart').count(),0);checks.push('changing field permissions invalidates historical comparisons and curves');
  await nav('数据与需求');await page.getByRole('button',{name:'恢复示例',exact:true}).click();await page.getByLabel('BER 上限',{exact:true}).fill('-1');assert(await page.getByRole('button',{name:'查看方法比较',exact:true}).isDisabled());await nav('方法选择');assert.equal(await page.locator('.method-table').count(),0);checks.push('invalid/negative thresholds do not create passing candidates');
  await nav('数据与需求');await page.getByRole('button',{name:'恢复示例',exact:true}).click();await page.getByLabel('保护任务',{exact:true}).selectOption('detection');await nav('方法选择');assert.equal(await page.locator('.method-table').count(),0);checks.push('existence detection does not reuse BER-based message results');
  await nav('数据与需求');await page.getByRole('button',{name:'恢复示例',exact:true}).click();await page.getByLabel('消息长度',{exact:true}).fill('128');await nav('方法选择');assert.equal(await page.locator('.method-table').count(),0);checks.push('message length change invalidates the 64-bit historical evidence');
  await nav('数据与需求');await page.getByRole('button',{name:/ERA5 气象/}).click();assert.equal(await page.getByLabel('任务损失上限',{exact:true}).count(),1);await page.getByLabel('任务损失上限',{exact:true}).fill('0');await nav('方法选择');assert((await page.locator('.stat-accent').innerText()).includes('0'));checks.push('ERA5 model-performance requirements affect selection');
  await nav('数据与需求');await page.getByRole('button',{name:/RNA-Seq 生物医学/}).click();await page.getByLabel('用途阈值',{exact:true}).fill('100');await nav('方法选择');assert.equal(await page.locator('.method-table tbody tr').count(),2);assert((await page.locator('.boundary-details').innerText()).includes('未纳入本比较组'));checks.push('RNA-Seq respects its separate comparable group and higher-is-better overlap threshold');
  await nav('数据与需求');await page.getByLabel('上传 CSV 数据',{exact:true}).setInputFiles({name:'new_table.csv',mimeType:'text/csv',buffer:Buffer.from('id,a,b,note\n1,1.25,2,"<b>sample</b>"\n2,1.5,3,hello\n')});await page.getByRole('heading',{name:'数据预览',exact:true}).waitFor();assert.equal(await page.getByLabel('a 修改权限',{exact:true}).inputValue(),'unknown');assert.equal(await page.locator('.file-summary').innerText().then(t=>t.includes('2 行 · 4 列')),true);assert.equal(await page.locator('table b').count(),0);await nav('方法选择');assert.equal(await page.locator('.method-table').count(),0);assert((await page.locator('.empty-state').innerText()).includes('尚未核验兼容性'));await snapshot('05_new_data_pending.png');checks.push('new CSV parses locally, leaves permissions unconfirmed, escapes HTML and has no fabricated metrics');
  const downloadPromise=page.waitForEvent('download');await page.getByRole('button',{name:'导出选择记录',exact:true}).click();const download=await downloadPromise;const outFile=path.join(output,'export_upload_selection.json');await download.saveAs(outFile);const exported=JSON.parse(await fs.readFile(outFile,'utf8'));assert.equal(exported.isNewExperiment,false);assert.equal(exported.scopeValid,false);assert.equal(exported.decisions.length,0);checks.push('new-input export has no historical decisions or invented experiment');
  await nav('数据与需求');await page.getByLabel('上传 CSV 数据',{exact:true}).setInputFiles({name:'bad.csv',mimeType:'text/csv',buffer:Buffer.from('a,a\n1,2\n')});await page.getByRole('alert').waitFor();assert((await page.getByRole('alert').innerText()).includes('字段名'));checks.push('duplicate CSV headers rejected');
  await page.getByRole('button',{name:'已有结果',exact:true}).click();await page.getByRole('button',{name:/OISST 海洋/}).click();await page.getByRole('button',{name:'来源与比较边界'}).click();await page.getByRole('dialog').waitFor();assert((await page.getByRole('dialog').innerText()).includes('历史编码及重复协议'));await page.keyboard.press('Escape');assert.equal(await page.getByRole('dialog').count(),0);checks.push('source hashes and historical protocol are accessible; dialog closes by keyboard');
  await page.setViewportSize({width:390,height:844});
  for(const [name,file] of [['数据与需求','mobile_data.png'],['方法选择','mobile_methods.png'],['参数比较','mobile_parameters.png']]){await nav(name);await snapshot(file)}
  checks.push('all 3 pages render at 390px with no horizontal viewport overflow');
  await page.reload();await page.getByRole('heading',{name:'参数比较',exact:true}).waitFor();checks.push('hash navigation survives reload');
  assert.deepEqual(pageErrors,[]);assert(recordedRequests.every(r=>r.method==='GET'));assert(recordedRequests.every(r=>new URL(r.url).origin===new URL(base).origin));checks.push('no uncaught browser errors, external requests, POSTs or experiment execution');
  await fs.writeFile(path.join(output,'browser-acceptance.json'),JSON.stringify({status:'passed',checkedAt:new Date().toISOString(),browser:browser.version(),checks,pageErrors,experimentsRun:0},null,2)+'\n');console.log(JSON.stringify({status:'passed',checks:checks.length,output}));
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)});
