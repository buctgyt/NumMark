"""Combine completed K1 artifacts without training, prediction or re-embedding."""
from pathlib import Path
import csv
import html
import importlib.util
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_k1_extensions_20261115'
TITLE='DryBean_HTRU2_四种水印用途实验结果'


def build():
    read=lambda p:json.loads(Path(p).read_text())
    config=read(ROOT/'configs/rp1/k1_extensions_v4.json')
    summary=read(OUT/'run_summary.json');verification=read(OUT/'independent_verification.json')
    first=ROOT/'reports/rp1_k1_watermark_utility_20261114'
    grouped=ROOT/'reports/rp1_k1_qim_grouped_20261114_v2'
    records=[(r,OUT) for r in summary['conditions']]
    records += [(r,grouped) for r in read(grouped/'run_summary.json')['conditions']]
    records += [(r,first) for r in read(first/'run_summary.json')['conditions'] if r['method']=='Li-T-lattice64']
    names={'dry_bean':'Dry Bean','htru2':'HTRU2'}
    methods={'ATBaM-lattice64-v1':'ATBaM','Li2005-lattice64-v1':'Li2005','QIM-grouped64-v2':'QIM（分组版）','Li-T-lattice64':'Li-T'}
    stages={'S1':'固定模型读取水印数据','S2':'水印数据训练'}
    protection=[];scores=[];controls=[];cost=[];details=[]
    for r,base in records:
        assert r['status']=='completed',r['condition']
        d,m,s=r['dataset'],r['method'],r['stage'];folder=base/r['condition'];inp=r['input_checks']
        prefix={'数据集':names[d],'算法':methods[m],'用途':s,'alpha':f"{r['alpha']:g}"}
        selected=r['embedding'].get('selected_scalar_cells',sum(r['embedding'].get('votes_per_bit',[])))
        if (folder/'representation_control/proposal.npy').exists():
            embedded=int(np.count_nonzero(np.load(folder/'watermarked/proposal.npy')-np.load(folder/'representation_control/proposal.npy')))
        else:embedded=inp['modified_cells']
        protection.append({**prefix,'误码／信息位':f"{r['recovery']['errors']}/{r['recovery']['information_bits']}",'BER':f"{r['recovery']['ber']:.6f}",
            '候选列数':str(len(r['mutable_columns'])),'原生嵌入选择单元':str(selected),'嵌入实际修改单元':str(embedded),
            '含转换总修改单元':str(inp['modified_cells']),'全部单元':str(inp['total_cells']),
            '总修改比例（%）':f"{100*inp['modified_cells']/inp['total_cells']:.4f}",'实际NRMSE':f"{inp['nrmse_all_fields_train_sd']:.8f}",
            '字段与预算':'通过' if inp['status']=='valid' else inp['status'],
            '预算登记':'逐单元＋显式NRMSE' if base==OUT else '历史逐单元协议',
            '来源':str((folder/'result.json').relative_to(ROOT))})
        represented={v['family']:v for v in r.get('representation_results',[])}
        for v in r['watermark_results']:
            assert v['status']=='completed'
            rep=represented.get(v['family']);delta=v['macro_f1_drop_pp'];rep_delta=rep['macro_f1_drop_pp'] if rep else 0.
            scores.append({**prefix,'模型':v['family'],'原始宏F1（%）':f"{100*v['original_macro_f1']:.5f}",
                '水印宏F1（%）':f"{100*v['metrics']['macro_f1']:.5f}",'宏F1下降（百分点）':f"{delta:.5f}",
                '准确率下降（百分点）':f"{v['accuracy_drop_pp']:.5f}",'转换宏F1下降（百分点）':f"{rep_delta:.5f}" if rep else '无转换',
                '相对转换对照的宏F1下降':f"{delta-rep_delta:.5f}" if rep else '同总下降',
                '预测改变（%）':f"{v['prediction_change_percent']:.5f}" if s=='S1' else '不适用',
                '结果来源':'本轮新增' if base==OUT else '已有结果复用'})
            details.append(dict(dataset=d,method=m,stage=s,alpha=r['alpha'],model=v['family'],macro_f1_drop_pp=delta,
                                representation_drop_pp=rep_delta,increment_drop_pp=delta-rep_delta))
            if base==OUT and rep:
                controls.append({**prefix,'模型':v['family'],'转换宏F1下降（百分点）':f"{rep_delta:.5f}",
                    '含水印总下降（百分点）':f"{delta:.5f}",'嵌入增量下降（百分点）':f"{delta-rep_delta:.5f}",
                    '转换对照':'复用Li-T已有结果' if r.get('representation_reused') else '本轮单次执行'})
        cost.append({**prefix,'嵌入耗时（秒）':f"{r['embed_seconds']:.6f}",'提取耗时（秒）':f"{r['extract_seconds']:.6f}",'记录方式':'单次调用，不含模型训练和磁盘I/O'})
    overview=[]
    for method,label in methods.items():
        for dataset,display in names.items():
            for stage in stages:
                group=[x for x in details if x['method']==method and x['dataset']==dataset and x['stage']==stage]
                worst=max(group,key=lambda x:x['macro_f1_drop_pp']);best=min(x['macro_f1_drop_pp'] for x in group)
                overview.append({'算法':label,'数据集':display,'用途':stage,'宏F1下降范围（百分点）':f"{best:.4f} ～ {worst['macro_f1_drop_pp']:.4f}",
                    '最大下降对应条件':f"{worst['model']}，alpha={worst['alpha']:g}",'比较数量':'3个模型 × 3档强度'})
    new_details=[v for v in details if v['method'] in config['methods']]
    worst=max(new_details,key=lambda x:x['macro_f1_drop_pp'])
    summary_data=dict(new_conditions=len(summary['conditions']),current_conditions=len(records),current_watermark_scores=len(scores),
                      new_max_drop=worst,all_current_ber_zero=all(r['recovery']['ber']==0 for r,_ in records),
                      verification={k:v for k,v in verification.items() if k!='assertions'},overview=overview)
    (OUT/'report_summary.json').write_text(json.dumps(summary_data,ensure_ascii=False,indent=2)+'\n')
    tables=[('新增用途结果',overview[:8]),('四种实现用途对照',overview),('48个条件保护与失真',protection),('144项分类评分',scores),('新增算法转换对照',controls),('单次计算开销',cost)]
    for title,rows in tables:
        assert rows and all(all(str(v).strip() for v in row.values()) for row in rows)
        with (OUT/(title+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    spec=importlib.util.spec_from_file_location('metric_doc',ROOT/'scripts/rp1/build_metric_framework_v4.py')
    lib=importlib.util.module_from_spec(spec);spec.loader.exec_module(lib);lib.OUT=OUT
    lib.make_workbook(tables,filename=TITLE+'.xlsx',verification='workbook_verification.json')
    def table(rows):
        return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in rows[0])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row.values())+'</tr>' for row in rows)+'</tbody></table></div>'
    body=f'<header><h1>Dry Bean、HTRU2：四种水印实现的用途实验</h1><p class="lead">新增 ATBaM、Li2005 的24个水印条件已完成，无攻击BER全部为0。合并已有分组QIM、Li-T后，共48个水印条件、144项分类比较。</p><p>新增实验中，最大的宏F1下降为 <strong>{worst["macro_f1_drop_pp"]:.4f} 个百分点</strong>，对应 {names[worst["dataset"]]}、{methods[worst["method"]]}、{worst["stage"]}、{worst["model"]}、alpha={worst["alpha"]:g}。这是该固定条件的观测结果。</p><nav><a href="{TITLE}.xlsx">下载Excel</a><a href="144项分类评分.csv">下载全部分类结果</a><a href="48个条件保护与失真.csv">下载保护与失真结果</a><a href="independent_verification.json">独立核验记录</a></nav></header>'
    body+='<section><h2>先看两种用途</h2><p><strong>S1：固定模型读取水印数据。</strong>原始模型和预处理器保持固定，只修改评价输入。</p><p><strong>S2：水印数据用于训练。</strong>使用水印训练特征和原始标签，按已选参数训练一次，在干净评价数据上评分。</p><p>主指标为宏F1下降，单位为百分点；正数表示下降，负数表示提高。表中的范围来自不同模型和强度，不是重复试验的波动区间。</p></section>'
    body+='<section><h2>新增算法的用途结果</h2>'+table(overview[:8])+'</section>'
    body+='<section><h2>这轮新增了什么</h2><p>ATBaM保留散列分组、低位覆盖、Arnold置乱与原生判决。固定修改Dry Bean的Perimeter、HTRU2的Profile_mean，不按分类成绩换列。水印消息是8×8二进制图，输入仍是数值特征表。</p><p>Li2005按原文S1—S5选择记录、属性、低位、掩码和消息位置；采用严格多数判决。Li-T与Li2005属于相关的哈希低位指纹方案，四种实现不等于四个完全独立的算法家族。</p><p>两种算法均直接承载固定64个信息位，没有附加CRC或纠错。逐单元预算与显式NRMSE预算在执行前登记，强度为0.001、0.01、0.05。</p></section>'
    body+='<section><h2>转换开销与计算复用</h2><p>Li2005的数值格转换与Li-T完全相同，36项转换对照成绩、其中18个训练模型直接复用。ATBaM只转换固定字段，新增36项转换对照成绩。新增水印训练36次，ATBaM转换对照训练18次；原始基线没有重训。</p><p>总用途变化包括数值转换和嵌入；下方另列相对转换对照的增量。各方法同时报告修改范围和实际NRMSE，用于解释用途变化。</p></section>'
    for title,rows in tables[1:]:body+='<details><summary>'+html.escape(title)+'</summary>'+table(rows)+'</details>'
    body+=f'<section><h2>核验与文件</h2><p>读取保存产物独立核验了24条消息提取结果、108项新评分和36项复用评分，共{verification["checks"]}项检查通过。核验没有重新嵌入、训练或调用预测。</p><p><a href="../../configs/rp1/k1_extensions_v4.json">冻结任务配置</a> · <a href="run_manifest.json">数据与代码版本</a> · <a href="admission_review.json">原文与接入说明</a> · <a href="../rp1_benchmark_policy_20261114/Benchmark规则统一与当前算法名单.html">当前算法名单</a></p><p>执行日期：2026年11月15日（北京时间）。旧QIM-raw64不参与本表。</p></section>'
    css="""@font-face{font-family:doc;src:url('../rp1_metric_framework_20261112_v4/ui_font.ttf')}*{box-sizing:border-box}body{margin:0;background:#f3f5f7;color:#26333e;font:16px/1.8 doc,'Microsoft YaHei',sans-serif}main{max-width:1280px;margin:auto;padding:22px}header,section,details{background:white;border:1px solid #dbe2e8;border-radius:8px;padding:22px;margin-bottom:18px}h1,h2{color:#000}h1{font-size:27px}h2{font-size:21px}.lead{background:#edf4f8;padding:16px}nav{display:flex;gap:18px;flex-wrap:wrap}a,summary{color:#225f86}summary{cursor:pointer;font-weight:bold}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px;margin:12px 0}th,td{border:1px solid #dce3e8;padding:9px;text-align:left;vertical-align:top;overflow-wrap:anywhere}th{background:#edf3f7}details table{min-width:1000px}@media(max-width:700px){main{padding:8px}header,section,details{padding:14px}table{min-width:740px}}"""
    (OUT/(TITLE+'.html')).write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+TITLE+'</title><style>'+css+'</style><main>'+body+'</main></html>')
    print(json.dumps({k:v for k,v in summary_data.items() if k not in ('verification','overview')},ensure_ascii=False))


if __name__=='__main__':build()
