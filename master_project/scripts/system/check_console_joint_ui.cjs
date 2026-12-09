/* Synthetic software fixtures, not paper results. */
const {chromium}=require('/tmp/datamark-browser/node_modules/playwright');
const fs=require('node:fs/promises'),assert=require('node:assert/strict');
const base='http://127.0.0.1:5189',prefix=base+'/api/console/v1',out='reports/system_maintenance/console_joint_v5';
(async()=>{
 const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
 const page=await browser.newPage({viewport:{width:1440,height:1080}});const errors=[],checks=[];
 page.on('pageerror',e=>errors.push(e.message));const headers={'X-DataMark-Client':'console-v1'};
 const post=async(path,data)=>{const r=await page.request.post(prefix+path,{headers,data});assert(r.ok(),await r.text());return r.json()};
 const get=async(path)=>{const r=await page.request.get(prefix+path);assert(r.ok(),await r.text());return r.json()};
 try{
 const raw='id,x,unused,y\n'+Array.from({length:180},(_,i)=>`${i},${(i%30)/10},${(i%11)/10},${2*(i%30)/10+1}`).join('\n');
 const d=(await(await page.request.post(prefix+'/datasets?filename=用途软件验证.csv',{headers:{...headers,'Content-Type':'text/csv'},data:Buffer.from(raw)})).json()).dataset;
 const p=await post('/plans',{dataset_id:d.id,fields:d.fields.map(f=>({name:f.name,permission:['x','unused'].includes(f.name)?'allow':'protect',role:f.name==='id'?'id':f.name==='y'?'target':'attribute',max_abs_change:['x','unused'].includes(f.name)?1:null})),methods:[{method:'QIM',parameters:[.5]}],protection:{message_bits:64,attacks:[]},utility:{downstream_task:'regression',target_column:'y',feature_columns:['x'],task_reference:'software-ridge',task_loss_max:0}});
 for(const c of p.candidates){const e=await post('/executions',{plan_id:p.id,candidate_id:c.id,message:'10'.repeat(32),key:'joint-ui-fixed-key'});for(let i=0;i<100;i++){const r=await get('/executions/'+e.record.id);if(r.status==='completed')break;assert(r.status==='running');await page.waitForTimeout(100)}}
 await page.goto(base+'/#new/parameters?plan='+p.id);await page.getByTestId('utility-panel').waitFor();
 const panel=page.getByTestId('utility-panel');await panel.getByLabel('用途模型',{exact:true}).selectOption('ridge');await panel.getByRole('button',{name:'准备固定模型',exact:true}).click();
 await panel.getByText(/原始 RMSE：/).waitFor();checks.push('fixed model prepared from UI; baseline and reference displayed');
 await panel.getByRole('button',{name:'评价当前比较组（2 组）',exact:true}).click();
 await panel.getByTestId('joint-results').getByText('任务评价输入未改变，不能归因于算法更优',{exact:false}).waitFor();
 assert((await panel.getByTestId('joint-results').innerText()).includes('不满足要求'));
 checks.push('joint table retains failed utility candidate and identifies irrelevant carrier');
 const before=await get('/plans/'+p.id+'/utility-records');await panel.getByRole('button',{name:'评价当前比较组（2 组）',exact:true}).click();await panel.getByText(/新增 0 条用途评价/).waitFor();const after=await get('/plans/'+p.id+'/utility-records');assert.equal(before.records.length,after.records.length);checks.push('repeat action reuses measurements and does not create experiments');
 const url=await panel.getByText('下载联合筛选报告',{exact:true}).getAttribute('href');const downloaded=await(await page.request.get(base+url)).json();assert.equal(downloaded.rows.length,2);checks.push('report export agrees with two measured configurations');
 await panel.screenshot({path:out+'/joint-panel-desktop.png'});assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
 await page.setViewportSize({width:390,height:844});assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));await panel.screenshot({path:out+'/joint-panel-mobile.png'});checks.push('desktop and mobile layout fit viewport');
 assert.deepEqual(errors,[]);checks.push('no browser runtime errors');
 await fs.writeFile(out+'/browser-acceptance.json',JSON.stringify({checks,passed:checks.length,errors},null,2));
 console.log(JSON.stringify({passed:checks.length,plan:p.id}));
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)});
