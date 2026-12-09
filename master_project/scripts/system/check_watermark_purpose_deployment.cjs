const {chromium}=require('playwright'),assert=require('node:assert/strict'),fs=require('node:fs');
(async()=>{const b=await chromium.launch({headless:true,args:['--no-sandbox']});const p=await b.newPage({viewport:{width:1480,height:1050}});const errors=[],checks=[];p.on('pageerror',e=>errors.push(e.message));const base='http://127.0.0.1:8765',out='reports/system_maintenance/web_purpose_v11/';
try{
 const index=JSON.parse(fs.readFileSync(out+'real_cases.json','utf8'));
 for(const c of index.cases){await p.goto(base+'/#purpose/'+c.run_id);await p.locator('#purpose-output h2:has-text("选择策略")').waitFor();assert((await p.locator('#purpose-output').innerText()).includes('72 / 72'));
  assert((await p.locator('#purpose-output').innerText()).includes('本次加入任务约束未进一步改变'));
  assert((await p.locator('#purpose-output').innerText()).includes(c.name==='spambase'?'负计数':'未出现负长度'));
  await p.locator('#purpose-output details > summary:has-text("方案、冻结")').click();await p.click('#purpose-verify');await p.locator('#purpose-verify-result:has-text("核对通过")').waitFor();
  await p.locator('#purpose-output details > summary:has-text("方案、冻结")').click();
  await p.screenshot({path:out+c.name+'-production.png',fullPage:false});checks.push(c.name+' real frozen run renders, explicit limitations and verification pass');
 }
 await p.setViewportSize({width:390,height:844});assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));await p.screenshot({path:out+'production-mobile.png',fullPage:false});
 await p.goto(base+'/#purpose');await p.locator('#purpose-history a').nth(1).waitFor();assert((await p.locator('#purpose-history').innerText()).includes('邮件分类'));assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
 const catalog=await(await p.request.get(base+'/api/purpose/catalog')).json();assert(catalog.examples.every(e=>e.preset.configuration.bounds[0]===0));
 checks.push('Both saved real cases in history; mobile width fits; revised example presets enforce nonnegative carriers');
 assert.equal((await p.request.get(base+'/purpose.js',{headers:{Host:'127.0.0.1:18765',Origin:'http://127.0.0.1:18765'}})).status(),200);
 checks.push('Deployed local service accepts existing SSH forwarded authority');assert.deepEqual(errors,[]);fs.writeFileSync(out+'deployment-acceptance.json',JSON.stringify({checks,errors},null,2));console.log(checks);
}finally{await b.close();}})().catch(e=>{console.error(e);process.exit(1)});
