// Read-only browser acceptance: any attempted mutation fails the test.
const {chromium}=require('/tmp/datamark-browser/node_modules/playwright');
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve(__dirname,'../..'),out=root+'/reports/system_maintenance/console_selection_v7';
fs.mkdirSync(out,{recursive:true});
const base=process.env.SELECTION_URL||'http://127.0.0.1:5191';
(async()=>{const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
const page=await browser.newPage({viewport:{width:1440,height:1050},acceptDownloads:true}),errors=[],mutations=[],checks=[];
page.on('pageerror',e=>errors.push(e.message));
await page.route('**/*',route=>{if(!['GET','HEAD'].includes(route.request().method())){mutations.push(route.request().method()+' '+route.request().url());return route.abort()}return route.continue()});
const stage=i=>page.getByTestId(`selection-stage-${i}`);
async function count(i,n){await stage(i).waitFor();await page.waitForFunction(({i,n})=>document.querySelector(`[data-testid="selection-stage-${i}"] strong`)?.textContent===`${n}组保留`,{i,n})}
try{
 await page.goto(base+'/#cases/wine');await count(3,4);assert.equal(await page.getByTestId('joint-results').locator('tbody tr').count(),11);checks.push('Wine: all 11 candidates, 4 retained');
 await page.getByRole('button',{name:'Shehab · 0.2 · alcohol 无攻击恢复 实测不满足',exact:true}).click();assert((await page.getByTestId('selection-detail').innerText()).includes('17.1875%'));checks.push('Measured clean BER failure opens its actual evidence');
 await page.getByLabel('可视化保护条件',{exact:true}).selectOption('clean');await page.getByLabel('参数曲线方法',{exact:true}).selectOption('Shehab');
 await page.getByText('参数收益与代价',{exact:true}).scrollIntoViewIfNeeded();await page.screenshot({path:out+'/wine-parameter-comparison.png'});
 await page.getByLabel('已有结果比较条件',{exact:true}).selectOption('delete_10_50');await count(3,0);assert((await stage(3).innerText()).includes('4 组待确认'));
 await page.getByRole('button',{name:'QIM · 0.025 · alcohol 攻击要求 接口不支持',exact:true}).click();assert((await page.getByTestId('selection-detail').innerText()).includes('接口不支持'));checks.push('Unsupported deletion is unresolved, not measured BER failure');
 await page.getByLabel('筛选配置状态',{exact:true}).selectOption('unresolved');assert.equal(await page.getByTestId('joint-results').locator('tbody tr').count(),4);await stage(0).click();await count(0,8);assert.equal(await page.getByTestId('joint-results').locator('tbody tr').count(),11);checks.push('Stage and state filters preserve the full candidate denominator');
 await page.getByLabel('已有结果比较条件',{exact:true}).selectOption('zero_10_50');await count(3,4);
 const dlPromise=page.waitForEvent('download');await page.getByRole('button',{name:'导出当前选择依据',exact:true}).click();const dl=await dlPromise;await dl.saveAs(out+'/browser-export.json');const exported=JSON.parse(fs.readFileSync(out+'/browser-export.json'));assert.equal(exported.kind,'saved_evidence_view');assert.equal(exported.rows.length,11);assert.equal(exported.new_experiments,0);checks.push('Export contains current rules, measurements and candidate reasons');
 await page.evaluate(()=>window.scrollTo(0,0));await page.screenshot({path:out+'/wine-selection-flow.png'});
 await page.getByLabel('已有结果数据集',{exact:true}).selectOption('energy');await count(3,0);await page.getByText('预览不同阈值下的选择',{exact:true}).click();await page.getByLabel('启用阈值预览',{exact:true}).check();await page.getByLabel('预览RMSE增量上限',{exact:true}).fill('0.5');await count(3,1);assert((await page.locator('.selection-preview-notice').innerText()).includes('尚未保存'));checks.push('Energy: local threshold preview retains Shehab 0.5 without saving or execution');
 await page.getByRole('button',{name:'Shehab · 0.5 · T1 用途要求 满足',exact:true}).click();assert((await page.getByTestId('selection-detail').innerText()).includes('0.42369378'));await page.getByTestId('selection-flow').screenshot({path:out+'/energy-threshold-preview.png'});
 await page.getByLabel('预览RMSE增量上限',{exact:true}).fill('-1');await page.getByRole('alert').waitFor();assert.equal(await page.getByTestId('joint-results').count(),0);await page.getByRole('button',{name:'恢复已保存要求',exact:true}).click();await count(3,0);checks.push('Invalid thresholds hide decisions; reset restores original rules');
 await page.getByLabel('已有结果比较条件',{exact:true}).selectOption('zero_10_50');await count(3,0);assert((await page.getByTestId('joint-results').innerText()).includes('缺少证据'));checks.push('Unqualified original model cannot establish utility preservation');
 await page.getByLabel('已有结果数据集',{exact:true}).selectOption('bike');await count(3,3);await page.getByLabel('可视化用途指标',{exact:true}).selectOption('prediction');await page.getByLabel('可视化保护条件',{exact:true}).selectOption('zero:50');checks.push('Bike: 3 retained, alternative diagnostic metric and attack are selectable');
 await page.getByLabel('已有结果数据集',{exact:true}).selectOption('wine');await count(3,4);await page.setViewportSize({width:390,height:844});await page.evaluate(()=>window.scrollTo(0,0));await page.screenshot({path:out+'/wine-mobile.png',fullPage:true});const dimensions=await page.evaluate(()=>({width:document.documentElement.clientWidth,scroll:document.documentElement.scrollWidth}));assert(dimensions.scroll<=dimensions.width+1,JSON.stringify(dimensions));checks.push('390 px layout has no page-level horizontal overflow');
 assert.deepEqual(errors,[]);assert.deepEqual(mutations,[]);fs.writeFileSync(out+'/browser_checks.json',JSON.stringify({passed:checks.length,checks,page_errors:errors,mutations,new_experiments:0},null,2));console.log(JSON.stringify({passed:checks.length,errors,mutations}));
}finally{await browser.close()}})().catch(e=>{console.error(e);process.exit(1)});
