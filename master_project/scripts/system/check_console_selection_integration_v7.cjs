// Existing saved Wine records as GET API fixtures. No writable backend involved.
const {chromium}=require('/tmp/datamark-browser/node_modules/playwright');
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve(__dirname,'../..'),out=root+'/reports/system_maintenance/console_selection_v7';
const full=JSON.parse(fs.readFileSync(root+'/reports/system_maintenance/console_joint_v6/wine_results.json'));
const c=JSON.parse(fs.readFileSync(root+'/apps/watermark-console/public/data/selection-cases/wine.json'));
const d=JSON.parse(require('node:child_process').execFileSync('python',['-c',
 "import sqlite3,json,sys; c=sqlite3.connect('file:results/system_console_joint_v6/console.sqlite3?mode=ro',uri=True); d=json.loads(c.execute('select profile from datasets where id=?',(sys.argv[1],)).fetchone()[0]); d['preview']=[]; print(json.dumps(d))",c.plan.dataset.id],{cwd:root,encoding:'utf8'}));
(async()=>{const browser=await chromium.launch({headless:true,args:['--no-sandbox']});const page=await browser.newPage({viewport:{width:1440,height:1080}}),errors=[],unexpected=[],writes=[];
page.on('pageerror',e=>errors.push(e.message));
await page.route('**/api/console/v1/**',async route=>{
 const r=route.request(),u=new URL(r.url()),p=u.pathname.replace('/api/console/v1','');
 if(r.method()!=='GET'){writes.push(r.method()+' '+p);return route.abort()}
 let data;
 if(p==='/health')data={status:'ready',execution_enabled:true,robustness_enabled:true,utility_enabled:true};
 else if(p==='/catalog')data=full.plan.catalog;
 else if(p==='/datasets')data={datasets:[d]};
 else if(p===`/datasets/${d.id}`)data=d;
 else if(p===`/datasets/${d.id}/plans`)data={plans:[{id:c.plan.id,revision:c.plan.revision,name:c.plan.spec.name}]};
 else if(p===`/plans/${c.plan.id}`)data=full.plan;
 else if(p.endsWith('/executions'))data={executions:c.records};
 else if(p.endsWith('/robustness-plans'))data={plans:c.views.map(v=>v.attackPlan)};
 else if(p.startsWith('/robustness-plans/'))data=Object.values(full.scopes).find(v=>v.protection.attack_plan.id===p.split('/')[2])?.protection;
 else if(p.endsWith('/utility-records'))data={records:[c.views[0].joint.task,...c.views[0].joint.rows.map(r=>r.utility).filter(Boolean)]};
 else if(p.endsWith('/joint-assessment')){const v=c.views.find(v=>v.attackPlan.id===u.searchParams.get('attack_plan_id'));data=v?v.joint:{...c.views[0].joint,rows:c.views[0].joint.rows.map(r=>({...r,conditions:[]}))}}
 if(!data){unexpected.push(p);return route.fulfill({status:404,json:{detail:'Unexpected test GET'}})}
 return route.fulfill({json:data});
});
try{await page.goto('http://127.0.0.1:5191/#new/parameters?plan='+c.plan.id);const panel=page.getByTestId('utility-panel');await panel.waitFor();await panel.getByLabel('已登记用途任务',{exact:true}).selectOption(c.views[0].joint.task.id);await panel.getByLabel('联合筛选攻击计划',{exact:true}).selectOption(c.views.find(v=>v.id==='zero_10_50').attackPlan.id);
 await page.waitForFunction(()=>document.querySelector('[data-testid="selection-stage-3"] strong')?.textContent==='4组保留');assert.equal(await panel.getByTestId('joint-results').locator('tbody tr').count(),11);assert((await panel.innerText()).includes('评价当前比较组（8 组）'));await panel.getByTestId('selection-flow').screenshot({path:out+'/workspace-selection-flow.png'});
 await panel.getByLabel('联合筛选攻击计划',{exact:true}).selectOption(c.views.find(v=>v.id==='delete_10_50').attackPlan.id);await page.waitForFunction(()=>document.querySelector('[data-testid="selection-stage-3"] strong')?.textContent==='0组保留');assert((await page.getByTestId('selection-stage-3').innerText()).includes('4 组待确认'));
 assert.deepEqual(errors,[]);assert.deepEqual(unexpected,[]);assert.deepEqual(writes,[]);fs.writeFileSync(out+'/integration_checks.json',JSON.stringify({passed:2,checks:['New-data workbench uses saved execution group, displays all candidates and joint measurements','Changing attack plan resets local view and correctly distinguishes unsupported from measured failures'],api_mode:'read-only GET fixtures from saved Wine evidence',errors,unexpected,writes,new_experiments:0},null,2));console.log('2 integration checks passed; no API mutations');
}finally{await browser.close()}})().catch(e=>{console.error(e);process.exit(1)});
