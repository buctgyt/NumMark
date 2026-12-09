"""Render the actual K1 configurations and recorded baseline results, without fitting."""
from pathlib import Path
import csv
import hashlib
import html
import importlib.util
import json
import zipfile
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_k1_baselines_20261114'
TITLE='K1_三套分类任务配置与原始结果'
NAMES={'dry_bean':'Dry Bean','htru2':'HTRU2','gas_drift':'气体传感器'}


def build():
    bundle=json.loads((ROOT/'configs/rp1/k1_execution_v1.json').read_text())
    e=html.escape
    def table(rows):
        return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+e(k)+'</th>' for k in rows[0])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+e(str(v))+'</td>' for v in r.values())+'</tr>' for r in rows)+'</tbody></table></div>'
    def percent(v):return f'{100*v:.2f}%'
    configs={d:json.loads((ROOT/path).read_text()) for d,path in bundle['datasets'].items()}
    results={d:json.loads((OUT/d/'raw_quality.json').read_text()) for d in configs}
    prep={d:json.loads((OUT/d/'data/preparation.json').read_text()) for d in configs}
    summary=[];baselines=[];splits=[];chosen=[];parameters=[];constraints=[];stages=[];per_class=[];batch_rows=[];status=[]
    valid_count=0;fits=[]
    for d,c in configs.items():
        q=results[d];counts=prep[d]['counts']
        baselines.append({'数据集':NAMES[d],'训练多数类':q['majority_class'],'参照宏F1':percent(q['majority']['macro_f1']),'参照准确率':percent(q['majority']['accuracy'])})
        splits.append({'数据集':NAMES[d],'特征／类别':f"{len(c['data']['features'])}列／{len(c['data']['classes'])}类",'训练':str(sum(counts['train'].values())),'开发':str(sum(counts['dev'].values())),'评价':str(sum(counts['test'].values())),'划分规则':'批次1—5／6／7—10'if d=='gas_drift'else'一次分层分组60/20/20'})
        for f in (OUT/d/'candidates').glob('*/result.json'):fits.append(json.loads(f.read_text()))
        selection=json.loads((OUT/d/'selected_models.json').read_text())
        for item in q['results']:
            if item['status']!='scored':
                summary.append({'数据集':NAMES[d],'模型':item['family'],'宏F1':'未得到有效结果','准确率':'未得到有效结果','原始能力检查':item['status']});continue
            valid_count+=int(item['quality_pass'])
            failed=[str(b['batch']) for b in item['batches'] if not b['quality_pass']]
            verdict='通过'if item['quality_pass']else'未通过'
            if failed:verdict+='；批次'+','.join(failed)+'未通过'
            summary.append({'数据集':NAMES[d],'模型':item['family'],'宏F1':percent(item['metrics']['macro_f1']),'准确率':percent(item['metrics']['accuracy']),'原始能力检查':verdict})
            r=selection['selected'][item['family']]
            chosen.append({'数据集':NAMES[d],'模型':item['family'],'选中候选':item['candidate_id'],'开发宏F1':percent(item['dev_macro_f1']),'选中参数':json.dumps(r['params'],ensure_ascii=False),'原始模型文件':str((OUT/d/'candidates'/item['candidate_id']/'model.joblib').relative_to(ROOT))})
            for k in item['metrics']['per_class']:
                per_class.append({'数据集':NAMES[d],'模型':item['family'],'类别':k['label'],'实际数':str(k['support']),'预测数':str(k['predicted']),'Precision':percent(k['precision']),'Recall':percent(k['recall']),'F1':percent(k['f1'])})
            for b in item['batches']:
                zero=[k['label'] for k in b['metrics']['per_class'] if k['recall']==0]
                batch_rows.append({'批次':str(b['batch']),'模型':item['family'],'样本数':str(b['metrics']['n']),'宏F1':percent(b['metrics']['macro_f1']),'准确率':percent(b['metrics']['accuracy']),'检查':'通过'if b['quality_pass']else'未通过','召回为0的类别':','.join(zero)if zero else'无'})
        for m in c['models']:
            parameters.extend([{'数据集':NAMES[d],'模型':m['id'],'项目':'固定参数','规定':json.dumps(m['params'],ensure_ascii=False)},
                               {'数据集':NAMES[d],'模型':m['id'],'项目':'候选参数','规定':json.dumps(m['grid'],ensure_ascii=False)},
                               {'数据集':NAMES[d],'模型':m['id'],'项目':'候选数／输入','规定':str(m['candidate_count'])+'组；'+m['preprocessing']}])
        constraints.extend([{'数据集':NAMES[d],'项目':'硬约束','规定':'；'.join(c['input']['hard_constraints'])},
                            {'数据集':NAMES[d],'项目':'CSV保存','规定':c['input']['storage']},
                            {'数据集':NAMES[d],'项目':'其他处理','规定':c['input']['feature_processing']},
                            {'数据集':NAMES[d],'项目':'已完成检查','规定':f"{len(c['data']['features'])}列数值检查通过；CSV往返精确一致；重复额外行{prep[d]['duplicate_extra_rows']}条，整组划分；集合间无重复组交叉。"}])
        status.append({'数据集':NAMES[d],'参数与输入规则':'已登记','数据与划分':'已检查并保存','原始模型':'三类模型已评分'if all(x['status']=='scored'for x in q['results'])else'见候选失败记录','水印实验':'尚未运行'})
    stages=[{'用途':'S1：已有模型读取水印数据','改动':'只改评价特征；标签与身份固定','模型':'复用本轮选定的模型和标准化器','评分':'宏F1下降、准确率下降；另存类别改变率U08'},
            {'用途':'S2：用水印数据训练模型','改动':'只改训练特征；保留原始训练标签','模型':'固定本轮选中参数，各水印条件训练一次；各分支只用自身训练输入拟合标准化','评分':'同一原始评价集上比较宏F1与准确率下降'}]
    checks=[{'事项':'代码检查','状态':'8项合同测试通过：宏F1口径、缺类分母、非法预测、开发选参、分组划分、CSV精确往返、身份与修改列限制、标准化接口。'},
            {'事项':'模型次数','状态':f"{len(fits)}个不同候选配置，各拟合一次；完成{sum(r['status']=='completed'for r in fits)}个，其他状态{sum(r['status']!='completed'for r in fits)}个。未增加重复种子。"},
            {'事项':'数据细节','状态':'Dry Bean官方AspectRation显式映射到AspectRatio，仅改列名；重复记录保留并整组划分。HTRU2固定ARFF列序；气体保留时间批次。'},
            {'事项':'运行环境','状态':'Python3.10.20；scikit-learn1.6.1；单线程。使用项目独立环境，完整依赖与源文件哈希已保存。'},
            {'事项':'检查含义','状态':'原始宏F1高于训练多数类参照且各类Recall>0，表示具有基本辨别能力；原始分数和逐类表现同时展示。气体另逐批检查。'}]
    tables=[('准备状态',status),('原始分类结果',summary),('多数类参照',baselines),('固定划分',splits),('水印作用阶段',stages),('选中参数与模型',chosen),('候选模型参数',parameters),('输入约束',constraints),('逐类结果',per_class),('气体逐批结果',batch_rows),('执行记录',checks)]
    sections='<section id="scores"><h2>原始分类表现</h2>'+table(summary)+'<p>宏F1对全部类别等权平均；准确率按评价记录计算。气体主结果汇总批次7—10的7977条记录，逐批结果另列。</p></section>'
    sections+='<section id="ready"><h2>三套任务都准备到了哪一步</h2>'+table(status)+table(splits)+'</section>'
    gas_zero={r['family']:next(k for k in r['metrics']['per_class'] if k['label']=='6') for r in results['gas_drift']['results'] if r['status']=='scored'}
    gas_text='气体数据的类别6：'+ '；'.join(f"{family}识别出{k['TP']}/{k['support']}条（召回率{percent(k['recall'])}）" for family,k in gas_zero.items())+'。HGB虽达到预先规定的整体最低门槛，仍几乎漏掉该类；这不足以支持完整六分类用途有效。'
    admission=[{'数据集':'Dry Bean','下一步':'推进水印用途实验','依据':'三个原始模型均通过基本能力检查，原始分数及逐类结果已保存。'},
               {'数据集':'HTRU2','下一步':'推进水印用途实验','依据':'三个原始模型均通过基本能力检查；后续继续单列脉冲星类的查准与查全。'},
               {'数据集':'气体传感器','下一步':'暂不纳入主水印用途比较，保留跨批次困难案例','依据':gas_text}]
    tables.insert(1,('下一步取舍',admission))
    sections+='<section id="next"><h2>接下来进入水印用途实验</h2>'+table(admission)+'<p>原始模型和预测已保存。下一步先为Dry Bean和HTRU2登记水印算法、载荷、强度及实际修改字段，再接入下表两种用途。气体数据保留本轮全部结果，不据评价成绩扩网格或换划分。</p>'+table(stages)+'<p>本轮只训练原始分类模型，未运行水印或BER实验。</p></section>'
    sections+='<details id="details"><summary>展开：参数、约束、少数类与气体逐批结果</summary>'
    for ident,name,rows in [('references','多数类简单参照',baselines),('selected','实际选中的参数',chosen),('models','全部候选参数',parameters),('input','输入约束和数据检查',constraints),('classes','逐类结果',per_class),('batches','气体逐批结果',batch_rows),('execution','执行记录',checks)]:
        sections+='<section id="'+ident+'"><h2>'+name+'</h2>'+table(rows)+'</section>'
    sections+='<section><h2>可复核文件</h2><ul><li><a href="run_manifest.json">运行版本与文件哈希</a></li><li><a href="pip_freeze.txt">依赖版本</a></li><li><a href="contract_checks.txt">代码检查记录</a></li>'
    for d in configs:
        for target,label in [('raw_quality.json','完整分数与混淆矩阵'),('raw_predictions.csv','逐行预测'),('candidate_scores.csv','全部候选记录'),('data/preparation.json','数据与划分核验')]:
            sections+='<li><a href="'+d+'/'+target+'">'+NAMES[d]+'：'+label+'</a></li>'
    sections+='</ul></section></details>'
    css="""@font-face{font-family:doc;src:url('../rp1_metric_framework_20261112_v4/ui_font.ttf')}*{box-sizing:border-box}body{margin:0;background:#f3f5f7;color:#26333e;font:16px/1.8 doc,'Microsoft YaHei',sans-serif}main{max-width:1240px;margin:auto;padding:22px}header,section,details{background:white;border:1px solid #dbe2e8;border-radius:8px;padding:24px;margin-bottom:20px}h1,h2{color:black}h1{font-size:27px}h2{font-size:21px}a,summary{color:#225f86}.lead{background:#edf4f8;border-left:4px solid #386e8f;padding:14px}nav{display:flex;gap:18px;flex-wrap:wrap}table{width:100%;border-collapse:collapse;table-layout:fixed;font-size:14px}td,th{border:1px solid #dce3e8;padding:10px;text-align:left;vertical-align:top;overflow-wrap:anywhere}th{background:#edf3f7}tbody tr:nth-child(even){background:#fafbfc}.scroll{overflow:auto;margin:14px 0}details section{border:0;margin:0;padding:16px 0}summary{font-weight:bold;cursor:pointer}#selected table{table-layout:auto}#selected td:nth-child(5){min-width:250px}small{color:#58666f}@media(max-width:700px){main{padding:8px}header,section,details{padding:14px}table{min-width:700px}h1{font-size:23px}}@media print{nav{display:none}main{padding:0;max-width:none}body{background:white}tr{break-inside:avoid}@page{size:A3 landscape;margin:12mm}}"""
    js="""<script>function reveal(){const e=document.getElementById(decodeURIComponent(location.hash.slice(1)));if(!e)return;for(let p=e;p;p=p.parentElement)if(p.tagName==='DETAILS')p.open=true;e.scrollIntoView()}addEventListener('hashchange',reveal);if(location.hash)reveal();addEventListener('beforeprint',()=>document.querySelectorAll('details').forEach(d=>{d.dataset.open=d.open;d.open=true}));addEventListener('afterprint',()=>document.querySelectorAll('details').forEach(d=>d.open=d.dataset.open==='true'));</script>"""
    lead=f'三套任务已完成代码与原始实验。Dry Bean和HTRU2可推进水印用途比较；气体数据几乎漏识别类别6，暂不作为主结论依据。按预先规定的整体最低门槛，{valid_count}/9个模型通过；完整取舍结合逐类结果列在下方。'
    page=f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{TITLE}</title><style>{css}</style></head><body><main><header><small>2026-11-14 · K1当前执行记录</small><h1>三套分类任务：配置与原始结果</h1><p class="lead">{lead}</p><p>模型只按原始开发集选参，原始评价结果未用于调整参数。全部结果与失败记录保留。</p><nav><a href="#scores">分类结果</a><a href="#ready">准备状态</a><a href="#next">下一步</a><a href="#details">参数与详细结果</a><a href="{TITLE}.xlsx">下载Excel</a></nav></header>{sections}</main>{js}</body></html>'
    from k1_execution_notice import add_execution_notice
    (OUT/(TITLE+'.html')).write_text(add_execution_notice(page))
    spec=importlib.util.spec_from_file_location('metric_doc',ROOT/'scripts/rp1/build_metric_framework_v4.py');lib=importlib.util.module_from_spec(spec);spec.loader.exec_module(lib);lib.OUT=OUT
    lib.make_workbook(tables,filename=TITLE+'.xlsx',verification='workbook_verification.json')
    assert all(str(v).strip() for _,rows in tables for row in rows for v in row.values())
    ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(OUT/(TITLE+'.xlsx')) as z:
        for i,(name,rows) in enumerate(tables,1):
            sh=ET.fromstring(z.read(f'xl/worksheets/sheet{i}.xml'));back=[[''.join(c.itertext())for c in r.findall('s:c/s:is',ns)]for r in sh.findall('s:sheetData/s:row',ns)]
            assert back==[list(rows[0])]+[list(r.values())for r in rows],name
    (OUT/'report_verification.json').write_text(json.dumps({'passed':True,'sheets':len(tables),'candidate_records':len(fits),'overall_quality_pass_models':valid_count,'watermark_experiments_run':False},ensure_ascii=False,indent=2)+'\n')
    pointer={'version':'1.0','date':'2026-11-14','status':'original_baselines_completed','config':'configs/rp1/k1_execution_v1.json','report':str((OUT/(TITLE+'.html')).relative_to(ROOT)),'run_manifest':str((OUT/'run_manifest.json').relative_to(ROOT)),'watermark_experiments_run':False,'task_configs':bundle['datasets']}
    pointer['recommended_primary_datasets']=['dry_bean','htru2']
    pointer['deferred_primary_datasets']={'gas_drift':'原始模型几乎漏识别类别6，保留跨批次困难案例'}
    current=ROOT/'configs/rp1/k1_current_execution.json'
    if not current.exists() or not json.loads(current.read_text()).get('watermark_experiments_run'):
        current.write_text(json.dumps(pointer,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'report':str(OUT/(TITLE+'.html')),'candidate_records':len(fits),'quality_pass':valid_count},ensure_ascii=False))


if __name__=='__main__':build()
