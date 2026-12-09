"""Read completed artifacts and publish cumulative protection/utility results."""
from pathlib import Path
import csv,html,importlib.util,json
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_k1_extensions_20261115_v5'
TITLE='DryBean_HTRU2_八种水印用途实验结果'
read=lambda p:json.loads(Path(p).read_text())
NAMES={'dry_bean':'Dry Bean','htru2':'HTRU2'}
METHODS={'Zhang2011-lattice64-v1':'Zhang2011','Gort2017-lattice64-v1':'Gort2017','Huang2009-lattice64-v1':'Huang2009','DCT2010-lattice64-v1':'DCT2010','ATBaM-lattice64-v1':'ATBaM','Li2005-lattice64-v1':'Li2005','QIM-grouped64-v2':'QIM（分组版）','Li-T-lattice64':'Li-T'}


def build():
    c=read(ROOT/'configs/rp1/k1_extensions_v5.json');verification=read(OUT/'independent_verification.json')
    sources=[OUT,ROOT/'reports/rp1_k1_extensions_20261115',ROOT/'reports/rp1_k1_qim_grouped_20261114_v2',ROOT/'reports/rp1_k1_watermark_utility_20261114']
    records=[(r,base) for base in sources for r in read(base/'run_summary.json')['conditions'] if r.get('method') in METHODS]
    protection=[];scores=[];controls=[];cost=[];diagnostics=[]
    for r,base in records:
        folder=base/r['condition'];inp=r['input_checks'];rec=r['recovery'];valid=inp['status']=='valid';eligible=valid and rec['ber']==0
        prefix={'数据集':NAMES[r['dataset']],'算法':METHODS[r['method']],'用途':r['stage'],'alpha':f"{r['alpha']:g}"}
        embedding=r['embedding'];selected=embedding.get('selected_scalar_cells',sum(embedding.get('votes_per_bit',[])))
        represented=folder/'representation_control/proposal.npy'
        embedded=int(np.count_nonzero(np.load(folder/'watermarked/proposal.npy')-np.load(represented))) if represented.exists() else inp['modified_cells']
        status='BER=0，字段与预算通过' if eligible else 'BER非零：保留用途观测' if valid else '字段或预算未通过'
        protection.append({**prefix,'误码/信息位':f"{rec['errors']}/{rec['information_bits']}",'BER':f"{rec['ber']:.6f}",'评价状态':status,
          '候选列数':len(r['mutable_columns']),'嵌入选择单元':selected,'嵌入实际修改单元':embedded,'含转换总修改单元':inp['modified_cells'],'全部单元':inp['total_cells'],
          '总修改比例（%）':f"{100*inp['modified_cells']/inp['total_cells']:.4f}",'实际NRMSE':f"{inp['nrmse_all_fields_train_sd']:.8f}",
          '字段与预算':'通过' if valid else '未通过','预算登记':'逐单元＋显式NRMSE' if base in sources[:2] else '历史逐单元协议','来源':str((folder/'result.json').relative_to(ROOT))})
        rep={v['family']:v for v in r.get('representation_results',[])}
        for v in r.get('watermark_results',[]):
            if v['status']!='completed':continue
            ref=rep.get(v['family']);rd=ref['macro_f1_drop_pp'] if ref else 0;delta=v['macro_f1_drop_pp']
            scores.append({**prefix,'模型':v['family'],'评价状态':status,'原始宏F1（%）':f"{100*v['original_macro_f1']:.5f}",'水印宏F1（%）':f"{100*v['metrics']['macro_f1']:.5f}",
              '宏F1下降（百分点）':f"{delta:.5f}",'准确率下降（百分点）':f"{v['accuracy_drop_pp']:.5f}",'转换宏F1下降（百分点）':f"{rd:.5f}" if ref else '无转换',
              '相对转换对照的宏F1下降':f"{delta-rd:.5f}" if ref else '同总下降','预测改变（%）':f"{v['prediction_change_percent']:.5f}" if r['stage']=='S1' else '不适用',
              '结果来源':'本轮新增' if base==OUT else '已有结果复用','来源':str((folder/'result.json').relative_to(ROOT))})
            if base==OUT and ref:controls.append({**prefix,'模型':v['family'],'转换宏F1下降（百分点）':f"{rd:.5f}",'含水印总下降（百分点）':f"{delta:.5f}",'嵌入增量下降（百分点）':f"{delta-rd:.5f}",'转换对照':'复用Li-T已有结果' if r.get('representation_reused') else '本轮执行'})
        cost.append({**prefix,'嵌入耗时（秒）':f"{r['embed_seconds']:.6f}",'提取耗时（秒）':f"{r['extract_seconds']:.6f}",'记录方式':'单次调用，不含模型训练和磁盘I/O'})
        if base==OUT:
            native=read(folder/'native_extraction.json');side=read(folder/'extraction_side.json')
            diagnostics.append({**prefix,'提取辅助信息':'4个初始中心向量' if r['method'].startswith('Huang') else '分组总数' if r['method'].startswith('DCT') else '无数据派生私有辅助信息',
              '辅助信息JSON字节':(folder/'extraction_side.json').stat().st_size,'嵌入未覆盖消息位置':embedding.get('uncovered_message_positions',0),
              '最终擦除位':rec['erasures_counted_as_errors'],'聚类分配是否变化':str(embedding.get('cluster_message_lengths')!=native.get('cluster_message_lengths')) if r['method'].startswith('Huang') else '不适用',
              '聚类归属摘要是否变化':str(embedding.get('assignments_sha256')!=native.get('assignments_sha256')) if r['method'].startswith('Huang') else '不适用',
              'DCT分组数':side.get('groups','不适用'),'DCT填零单元':embedding.get('padding_cells','不适用')})
    overview=[]
    for method,label in METHODS.items():
        subset=[r for r,_ in records if r['method']==method];bers=[r['recovery']['ber'] for r in subset]
        passed=[r for r in subset if r['input_checks']['status']=='valid' and r['recovery']['ber']==0]
        all_scores=[(v,r) for r in subset for v in r.get('watermark_results',[]) if v['status']=='completed']
        worst,r=max(all_scores,key=lambda vr:vr[0]['macro_f1_drop_pp'])
        overview.append({'算法':label,'已执行条件':len(subset),'BER=0且约束通过':len(passed),'BER非零条件':sum(b>0 for b in bers),'BER范围':f'{min(bers):.6f} ～ {max(bers):.6f}',
          '最大宏F1下降（百分点）':f"{worst['macro_f1_drop_pp']:.4f}",'对应条件':f"{NAMES[r['dataset']]} / {r['stage']} / {worst['family']} / alpha={r['alpha']:g}"})
    by_use=[]
    for method,label in METHODS.items():
        for d in NAMES:
            for stage in ['S1','S2']:
                group=[r for r,_ in records if (r['method'],r['dataset'],r['stage'])==(method,d,stage)]
                values=[v['macro_f1_drop_pp'] for r in group for v in r.get('watermark_results',[]) if v['status']=='completed']
                by_use.append({'算法':label,'数据集':NAMES[d],'用途':stage,'BER=0且约束通过':f"{sum(r['recovery']['ber']==0 and r['input_checks']['status']=='valid' for r in group)}/{len(group)}",'宏F1下降范围（百分点）':f'{min(values):.4f} ～ {max(values):.4f}','评分数':len(values)})
    new=[r for r,b in records if b==OUT];nonzero=[r for r in new if r['recovery']['ber']>0];new_scores=[(v,r) for r in new for v in r.get('watermark_results',[]) if v['status']=='completed'];worst,r=max(new_scores,key=lambda vr:vr[0]['macro_f1_drop_pp'])
    data=dict(new_algorithms=4,current_algorithms=len(METHODS),new_conditions=len(new),current_conditions=len(records),new_watermark_scores=len(new_scores),current_watermark_scores=len(scores),
      new_ber_zero=sum(r['recovery']['ber']==0 for r in new),new_nonzero_ber=len(nonzero),new_constraints_pass=sum(r['input_checks']['status']=='valid' for r in new),
      new_max_drop=dict(condition=r['condition'],model=worst['family'],drop_pp=worst['macro_f1_drop_pp'],ber=r['recovery']['ber']),overview=overview,verification={k:v for k,v in verification.items() if k!='assertions'})
    (OUT/'report_summary.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    tables=[('八种实现总览',overview),('分数据集与用途',by_use),('96个条件保护与失真',protection),('288项分类评分',scores),('新增算法转换对照',controls),('新增算法提取诊断',diagnostics),('单次计算开销',cost)]
    for title,rows in tables:
        assert all(all(str(v).strip() for v in row.values()) for row in rows)
        with (OUT/(title+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    spec=importlib.util.spec_from_file_location('metric_doc',ROOT/'scripts/rp1/build_metric_framework_v4.py');lib=importlib.util.module_from_spec(spec);spec.loader.exec_module(lib);lib.OUT=OUT
    lib.make_workbook(tables,filename=TITLE+'.xlsx',verification='workbook_verification.json')
    def table(rows):
        return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in rows[0])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row.values())+'</tr>' for row in rows)+'</tbody></table></div>'
    zero=data['new_ber_zero'];bad=data['new_nonzero_ber']
    body=f'<header><h1>Dry Bean、HTRU2：八种水印实现的用途实验</h1><p class="lead">本轮新增 Zhang2011、Gort2017、Huang2009、DCT2010，完成48个新条件、144项分类评分。合并已有结果，共8种实现、96个条件、288项分类评分。</p><p>新增条件中，{zero}个无攻击BER为0，{bad}个BER非零；{data["new_constraints_pass"]}个通过字段与失真预算检查。BER非零的条件单独标记，不能仅凭分类变化小就认定有效保护了数据。</p><nav><a href="{TITLE}.xlsx">下载Excel</a><a href="288项分类评分.csv">全部分类评分</a><a href="96个条件保护与失真.csv">保护与失真</a></nav></header>'
    body+='<section><h2>先看本轮结果</h2>'+table(overview[:4])+f'<p>最大宏F1下降为 {worst["macro_f1_drop_pp"]:.4f} 个百分点，对应 {html.escape(data["new_max_drop"]["condition"])}、{worst["family"]}。完整结果同时列出数值转换对照，便于区分转换与嵌入的影响。</p></section>'
    body+='<section><h2>两种用途保持不变</h2><p><strong>S1：固定模型读取水印数据。</strong>只修改评价输入，原始模型和预处理器固定。</p><p><strong>S2：水印数据用于训练。</strong>用水印训练特征和原始标签按已选参数训练一次，统一在干净评价数据上评分。</p><p>宏F1下降以百分点计，正数表示下降，负数表示提高。结果范围来自不同模型和强度，每个条件只运行一次。</p></section>'
    if nonzero:
        neg=[{'数据集':NAMES[v['dataset']],'算法':METHODS[v['method']],'用途':v['stage'],'alpha':v['alpha'],'嵌入选择单元':v['embedding']['selected_scalar_cells'],'未覆盖消息位':v['embedding']['uncovered_message_positions'],'误码/64':f"{v['recovery']['errors']}/64",'BER':v['recovery']['ber']} for v in nonzero]
        body+='<section><h2>无攻击仍有误码的条件</h2>'+table(neg)+'<p>Zhang2011的登记规则要求整数格至少有四位十进制有效数字。HTRU2在alpha=0.01时，S1/S2仅24/62个单元符合嵌入条件，分别留下48/22个未覆盖消息位；alpha=0.05时没有合格单元。缺失位按约定全部计误码。这说明当前数值适配与这两档格距不兼容。</p><p>DCT2010的三个误码条件均覆盖64位消息，但接收端最终投票仍有平票，最低档还出现1位错判。该固定分组与低位回写配置未实现无攻击完整恢复。</p><p>这些结果保留在保护与用途表中。原生提取结果完整记录，没有补位、改消息或修改参数后重跑。</p></section>'
    body+='<section><h2>新增方法及接入范围</h2><p>Zhang2011保留散列分组和有效数字资格检查；Gort2017保留多属性嵌入、MSB掩码和低位补偿。Huang2009提取时重新聚类，需保存4个初始中心；DCT2010对散列分组后的数值低位做8×8变换，需保存分组数。</p><p>四种均为论文机制的数值适配。论文未明确的哈希编码、簇长分配等子程序已逐项登记；这些适配会影响实验结论。水印消息固定为64位，受保护对象是数值表格。</p><p>八种实现中Li-T与Li2005同属相关低位指纹方案，不能把实现数量等同于独立算法家族数量。各方法实际修改覆盖和NRMSE分列，不作统一优劣排名。</p></section>'
    body+=f'<section><h2>复用与核验</h2><p>Zhang2011与Huang2009复用Li-T相同的转换对照；Gort2017与DCT2010新增转换对照。原始模型、划分和选参结果全部复用。本轮新增训练{verification["new_saved_training_fits_verified"]}次，复用转换对照训练记录{verification["reused_training_fits_verified"]}份。</p><p>保存产物通过{verification["checks"]}项只读核验：独立重算提取信息位、BER、混淆矩阵和分类指标，检查字段预算与训练输入。核验没有重新嵌入、训练或预测。</p></section>'
    for title,rows in tables:body+='<details><summary>'+html.escape(title)+'</summary>'+table(rows)+'</details>'
    body+='<section><h2>配置与证据</h2><p><a href="../../configs/rp1/k1_extensions_v5.json">冻结任务配置</a> · <a href="admission_review.json">原文与数值适配说明</a> · <a href="run_manifest.json">冻结数据与源码版本</a> · <a href="independent_verification.json">独立核验记录</a> · <a href="../rp1_benchmark_policy_20261114/Benchmark规则统一与当前算法名单.html">当前准入名单</a></p><p>旧QIM-raw64继续只作诊断，不进入本表。</p></section>'
    css="""@font-face{font-family:doc;src:url('../rp1_metric_framework_20261112_v4/ui_font.ttf')}*{box-sizing:border-box}body{margin:0;background:#f3f5f7;color:#26333e;font:16px/1.8 doc,'Microsoft YaHei',sans-serif}main{max-width:1280px;margin:auto;padding:22px}header,section,details{background:white;border:1px solid #dbe2e8;border-radius:8px;padding:22px;margin-bottom:18px}h1,h2{color:#000}h1{font-size:27px}h2{font-size:21px}.lead{background:#edf4f8;padding:16px}nav{display:flex;gap:18px;flex-wrap:wrap}a,summary{color:#225f86}summary{cursor:pointer;font-weight:bold}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px;margin:12px 0}th,td{border:1px solid #dce3e8;padding:9px;text-align:left;vertical-align:top;overflow-wrap:anywhere}th{background:#edf3f7}details table{min-width:1000px}@media(max-width:700px){main{padding:8px}header,section,details{padding:14px}table{min-width:740px}}"""
    (OUT/(TITLE+'.html')).write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+TITLE+'</title><style>'+css+'</style><main>'+body+'</main></html>')
    print(json.dumps({k:v for k,v in data.items() if k not in ('verification','overview')},ensure_ascii=False))

if __name__=='__main__':build()
