"""Decision-first report from saved K1 utility measurements; no experiment calls."""
from pathlib import Path
import csv
import html
import importlib.util
import json
import zipfile
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[2]
TITLE='DryBean_HTRU2_水印用途实验结果'


def build():
    read=lambda p:json.loads(Path(p).read_text())
    c=read(ROOT/'configs/rp1/k1_watermark_utility_v1.json');out=ROOT/c['output'];result=read(out/'run_summary.json')
    checks=read(out/'independent_verification.json');records=result['conditions'];e=html.escape
    names={'dry_bean':'Dry Bean','htru2':'HTRU2'};method_names={'QIM-raw64':'QIM（64位无编码）','Li-T-lattice64':'Li-T（固定精度）'}
    review_path=ROOT/'configs/rp1/k1_watermark_utility_review_v1.json'
    review=read(review_path) if review_path.exists() else None
    if review:
        method_names['QIM-raw64']='QIM（稀疏诊断；退出正式比较）'
    stages={'S1':'预测输入加水印','S2':'水印数据训练'}
    def num(x):return f'{x:.4f}'
    def interval(values):return num(min(values))+' ～ '+num(max(values))
    def table(rows):
        if not rows:return '<p>本组无已完成结果，见执行记录。</p>'
        return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+e(k)+'</th>' for k in rows[0])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+e(str(v))+'</td>'for v in r.values())+'</tr>'for r in rows)+'</tbody></table></div>'
    summary=[];scores=[];protection=[];controls=[];perclass=[];evidence=[];baselines=[]
    for d in c['datasets']:
        raw=read(ROOT/c['original_results']/d/'raw_quality.json')
        for v in raw['results']:
            baselines.append({'数据集':names[d],'模型':v['family'],'原始宏F1（%）':num(100*v['metrics']['macro_f1']),'原始准确率（%）':num(100*v['metrics']['accuracy'])})
        for method in c['methods']:
            for s in c['stages']:
                group=[r for r in records if r.get('dataset')==d and r.get('method')==method and r.get('stage')==s]
                values=[v for r in group for v in r.get('watermark_results',[]) if v['status']=='completed']
                if not values:continue
                worst=max(values,key=lambda v:v['macro_f1_drop_pp'])
                parent=next(r for r in group if worst in r.get('watermark_results',[]))
                summary.append({'数据集':names[d],'水印':method_names[method],'用途':stages[s],
                                '宏F1下降范围（百分点）':interval([v['macro_f1_drop_pp'] for v in values]),
                                '范围上端对应条件':f"{worst['family']}；预算{100*parent['alpha']:g}%训练标准差",
                                '已完成比较':str(len(values))+'/9'})
    for r in records:
        if 'recovery' not in r:continue
        d,m,s=r['dataset'],r['method'],r['stage'];alpha=100*r['alpha'];prefix={'数据集':names[d],'水印':method_names[m],'用途':stages[s],'预算／训练标准差':f'{alpha:g}%'}
        inp=r['input_checks'];recovery=r['recovery']
        protection.append({**prefix,'误码／总位数':f"{recovery['errors']}/{recovery['information_bits']}",
                           'BER':num(recovery['ber']),'输入与预算检查':inp['status'],
                           '实际修改单元':str(inp['modified_cells'])+'/'+str(inp['total_cells']),
                           '实际NRMSE':f"{inp['nrmse_all_fields_train_sd']:.7f}"})
        original_control={v['family']:v for v in r.get('representation_results',[]) if v['status']=='completed'}
        for v in r.get('watermark_results',[]):
            if v['status']!='completed':continue
            row={**prefix,'模型':v['family'],'原始宏F1（%）':num(100*v['original_macro_f1']),
                 '水印宏F1（%）':num(100*v['metrics']['macro_f1']),
                 '宏F1下降（百分点）':num(v['macro_f1_drop_pp']),
                 '原始准确率（%）':num(100*v['original_accuracy']),
                 '水印准确率（%）':num(100*v['metrics']['accuracy']),
                 '准确率下降（百分点）':num(v['accuracy_drop_pp']),
                 '预测类别变化（%）':num(v['prediction_change_percent']) if s=='S1' else 'S2仅比较任务性能'}
            scores.append(row)
            if v['family'] in original_control:
                control=original_control[v['family']]
                controls.append({**prefix,'模型':v['family'],
                                 '精度转换宏F1（%）':num(100*control['metrics']['macro_f1']),
                                 '转换造成的下降（百分点）':num(control['macro_f1_drop_pp']),
                                 '嵌水印新增下降（百分点）':num(100*(control['metrics']['macro_f1']-v['metrics']['macro_f1'])),
                                 '总下降（百分点）':num(v['macro_f1_drop_pp'])})
            for k in v['metrics']['per_class']:
                perclass.append({**prefix,'模型':v['family'],'类别':str(k['label']),'样本数':str(k['support']),
                                 'Precision':num(k['precision']),'Recall':num(k['recall']),'F1':num(k['f1'])})
        evidence.append({**prefix,'条件记录':r['condition']+'/result.json','载体':r['condition']+'/watermarked/carrier.csv','状态':r['status']})
    allvalues=[v for r in records for v in r.get('watermark_results',[]) if v['status']=='completed']
    zero=sum(r.get('recovery',{}).get('errors')==0 for r in records)
    worst=max(allvalues,key=lambda v:v['macro_f1_drop_pp']);wr=next(r for r in records if worst in r.get('watermark_results',[]))
    valid=sum(r.get('input_checks',{}).get('status')=='valid'for r in records)
    synopsis=f"已完成{result['completed']}/{result['condition_count']}个水印条件、{len(allvalues)}项模型用途比较。{zero}个条件的无攻击BER为0；{valid}个条件通过输入和预算检查。"
    if review:
        synopsis='方案纠正：QIM的12个条件、36项评分退出正式算法比较，保留为稀疏配置诊断。原批次共执行24个条件、72项水印评分，执行完成不代表方案审定通过。'
    observation=f"本批宏F1最大下降为{worst['macro_f1_drop_pp']:.4f}个百分点，出现在{names[wr['dataset']]}、{method_names[wr['method']]}、{stages[wr['stage']]}、{worst['family']}，预算为该列训练标准差的{100*wr['alpha']:g}%。"
    stage_rows=[{'用途':'S1：预测输入加水印','改哪里':'test特征','是否重新训练':'否；复用原始模型和预处理器','评价参照':'同一test的原始标签和已保存预测','主要结果':'宏F1下降；预测类别变化比例'},
                {'用途':'S2：水印数据训练','改哪里':'train特征','是否重新训练':'是；沿用原始开发集选定参数，各训练一次','评价参照':'统一在干净test评分，与原始模型比较','主要结果':'宏F1下降'}]
    method_rows=[{'实现':'QIM（64位无编码）','修改方式':'按密钥选择64个不同单元，每个单元承载一位','参数':'半周期q=预算×训练标准差；一个消息位对应一个单元','对照':'原始数值；无额外表示转换'},
                 {'实现':'Li-T（固定精度）','修改方式':'先转换为整数格；每行选择一列，按原实现嵌入消息位','参数':'gamma=1，xi=1；格距q=预算×训练标准差/1.5','对照':'原始数值＋仅精度转换；保留原算法的投票提取'}]
    fields=[]
    for d,spec in c['datasets'].items():
        task=read(ROOT/spec['config'])
        fields.append({'数据集':names[d],'本批修改列':'、'.join(task['data']['features'][j]for j in spec['mutable_indices']),
                       '保持固定':'其他特征、原始标签、行顺序和划分','依据':'按字段约束选择连续列，不使用标签或模型成绩'})
    next_steps=[{'顺序':'1','工作':'把已跑结果同步到研究内容二的分类用途结论表','已有依据':'两种用途分别报告；固定模型与水印训练都已完成'},
                {'顺序':'2','工作':'扩展已审定的BER型水印算法及实际可修改字段','已有依据':'复用当前划分、模型参数、评分和文件接口；扩展前登记具体参数与预算'},
                {'顺序':'3','工作':'形成算法间比较时，对齐消息长度、载体覆盖与实际失真','已有依据':'本批QIM仅64个单元，Li-T每行选一个单元；不能仅凭相同预算判算法优劣'}]
    if review:
        method_rows[0]['实现']='QIM（稀疏诊断；退出正式比较）'
        next_steps[0]={'顺序':'1','工作':'修正QIM载体分组与组内提取汇聚，单独登记新版本',
                       '已有依据':'旧实现将载体分组与额外编码帧绑定；应解除绑定，不能删掉分组后仅修改64个单元'}
    body='<header><p class="eyebrow">研究内容二 · 已知类别识别 · 2026-11-14</p><h1>Dry Bean与HTRU2：水印用途实验结果</h1><p class="lead">'+e(synopsis)+'</p><p>'+e(observation)+'</p><p><strong>判断：</strong>本批结果可以直接支持所列配置的分类变化结论。接下来应补齐水印算法覆盖；业务是否达标，需要另外给出用途允许的性能下降值。</p><nav><a href="#overview">先看结论</a><a href="#stages">两种用途</a><a href="#protection">保护核验</a><a href="#details">全部分数</a><a href="'+TITLE+'.xlsx">下载Excel</a></nav></header>'
    if review:
        body=body.replace('本批结果可以直接支持所列配置的分类变化结论。接下来应补齐水印算法覆盖；业务是否达标，需要另外给出用途允许的性能下降值。',
                          '首批QIM省略了载体分组与组内提取汇聚，不能代表项目原有分组方案。下一步先修正QIM适配；原始产物和Li-T结果保留。')
        body=body.replace('分类用途结论','分类用途结果')
    body+='<section id="overview"><h2>分类用途结论</h2><p>下降＝原始分数−水印分数，单位为百分点。负值表示本次分数上升，不解释为稳定收益。范围包含三个强度和三个模型，不是重复试验的区间。</p>'+table(summary)+'<p>QIM和Li-T的载体覆盖密度不同。下表同时报告实际修改单元和失真，本轮不按下降幅度给算法排名。</p></section>'
    if review:
        body=body.replace('<h2>分类用途结论</h2>','<h2>分类用途记录（QIM仅作诊断）</h2>')
    body+='<section id="stages"><h2>到底改了什么，是否重新训练</h2>'+table(stage_rows)+'<p>复用原始的单次分层分组划分；模型参数不再搜索。两种用途独立执行，不同时修改train和test。</p>'+table(fields)+'</section>'
    body+='<section id="protection"><h2>保护与输入核验</h2><p>每个条件嵌入同一份64位消息。BER在CSV保存、重新读取后计算；擦除位记误码，分母固定64。此处只核验无攻击提取，未测攻击鲁棒性。</p>'+table(protection)+'</section>'
    body+='<section><h2>下一步</h2>'+table(next_steps)+'</section>'
    body+='<details id="details"><summary>展开：72项水印评分、精度转换对照与复核文件</summary>'
    for d in names:
        for s in stages:
            group=[r for r in scores if r['数据集']==names[d] and r['用途']==stages[s]]
            body+='<section><h2>'+names[d]+' · '+stages[s]+'</h2>'+table(group)+'</section>'
    body+='<section><h2>Li-T：精度转换与嵌入的影响</h2><p>“转换造成的下降”比较原始与仅精度转换分支；“嵌水印新增下降”比较仅精度转换与水印分支；两项之和等于总下降。S2的三个分支分别用各自train拟合预处理器和模型。</p>'+table(controls)+'</section>'
    body+='<section><h2>实现和原始能力</h2>'+table(method_rows)+table(baselines)+'<p>三个预算为原始train标准差的0.1%、1%、5%，限定每个修改单元的最大绝对变化。NRMSE用同一train标准差逐列归一化，再对全部单元计算；它不是模型的StandardScaler。</p></section>'
    body+='<section><h2>可复核记录</h2><p>'+str(checks['checks'])+'项独立检查通过；读取保存产物复核，没有重训或重新预测。训练模型'+str(checks['saved_training_fits_verified'])+'次，包含精度转换对照。</p><ul>'
    for target,label in [('run_manifest.json','执行前冻结：参数、消息、密钥与输入哈希'),('run_summary.json','完整结果、逐类分数和混淆矩阵'),('independent_verification.json','独立复核'),('../../configs/rp1/k1_watermark_utility_v1.json','实验配置'),('../../scripts/rp1/run_k1_watermark_utility.py','执行代码'),('../rp1_k1_baselines_20261114/K1_三套分类任务配置与原始结果.html','原始分类基线')]:
        body+='<li><a href="'+e(target,quote=True)+'">'+label+'</a></li>'
    for r in records:
        body+='<li><a href="'+e(r['condition']+'/result.json',quote=True)+'">'+e(r['condition'])+'</a></li>'
    body+='</ul></section></details>'
    css="""@font-face{font-family:doc;src:url('../rp1_metric_framework_20261112_v4/ui_font.ttf')}*{box-sizing:border-box}body{margin:0;background:#f3f5f7;color:#26333e;font:16px/1.8 doc,'Microsoft YaHei',sans-serif}main{max-width:1320px;margin:auto;padding:22px}header,section,details{background:#fff;border:1px solid #dbe2e8;border-radius:8px;padding:24px;margin-bottom:20px}h1,h2{color:#000}h1{font-size:27px}h2{font-size:21px}.eyebrow{color:#546578;font-size:14px}.lead{background:#edf4f8;border-left:4px solid #386e8f;padding:16px;font-weight:600}a,summary{color:#225f86}nav{display:flex;gap:20px;flex-wrap:wrap}table{width:100%;border-collapse:collapse;font-size:14px;table-layout:fixed}th,td{border:1px solid #dce3e8;padding:9px;text-align:left;vertical-align:top;overflow-wrap:anywhere}th{background:#edf3f7}tbody tr:nth-child(even){background:#fafbfc}.scroll{overflow:auto;margin:14px 0}details section{border:0;margin:0;padding:16px 0}summary{font-weight:bold;cursor:pointer}#details table{min-width:1150px}li{overflow-wrap:anywhere}@media(max-width:700px){main{padding:8px}header,section,details{padding:14px}h1{font-size:23px}table{min-width:760px}}@media print{nav{display:none}main{padding:0;max-width:none}body{background:white}tr{break-inside:avoid}@page{size:A3 landscape;margin:12mm}}"""
    js="""<script>function reveal(){const e=document.getElementById(location.hash.slice(1));if(!e)return;for(let p=e;p;p=p.parentElement)if(p.tagName==='DETAILS')p.open=true;e.scrollIntoView()}addEventListener('hashchange',reveal);if(location.hash)reveal();addEventListener('beforeprint',()=>document.querySelectorAll('details').forEach(d=>{d.dataset.wasOpen=d.open;d.open=true}));addEventListener('afterprint',()=>document.querySelectorAll('details').forEach(d=>d.open=d.dataset.wasOpen==='true'));</script>"""
    page='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+TITLE+'</title><style>'+css+'</style></head><body><main>'+body+'</main>'+js+'</body></html>'
    from k1_execution_notice import add_execution_notice
    (out/(TITLE+'.html')).write_text(add_execution_notice(page))
    tables=[('用途结论',summary),('保护核验',protection),('水印评分',scores),('精度转换对照',controls),('逐类结果',perclass),('原始分数',baselines),('两种用途',stage_rows),('修改范围',fields),('实现说明',method_rows),('证据索引',evidence)]
    for title,rows in tables:
        assert rows and all(str(v).strip()for r in rows for v in r.values())
        with (out/(title+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    spec=importlib.util.spec_from_file_location('metric_doc',ROOT/'scripts/rp1/build_metric_framework_v4.py');lib=importlib.util.module_from_spec(spec);spec.loader.exec_module(lib);lib.OUT=out
    lib.make_workbook(tables,filename=TITLE+'.xlsx',verification='workbook_verification.json')
    ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(out/(TITLE+'.xlsx')) as z:
        for i,(title,rows) in enumerate(tables,1):
            sh=ET.fromstring(z.read(f'xl/worksheets/sheet{i}.xml'))
            back=[[''.join(cell.itertext())for cell in row.findall('s:c/s:is',ns)]for row in sh.findall('s:sheetData/s:row',ns)]
            assert back==[list(rows[0])]+[list(r.values())for r in rows],title
    (out/'report_verification.json').write_text(json.dumps({'status':'passed','sheets':len(tables),'rows':{k:len(v)for k,v in tables},'empty_cells':0,'xlsx_matches_source':True},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'report':str(out/(TITLE+'.html')),'summary':synopsis,'observation':observation},ensure_ascii=False))


if __name__=='__main__':build()
