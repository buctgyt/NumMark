"""Build method-level configurations and an explicit distortion report."""
from pathlib import Path
import csv,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import method_recovery_foundations_v1 as b
audit,OUT=b.audit,b.OUT
REPORT=ROOT/'reports/rp1_method_foundations_v1';CFG=ROOT/'configs/rp1/method_foundations_v1'

PARAMS={
 'ATBaM-adapted':'第0列；γ=1；低3位；Arnold变换5轮；8×8消息',
 'Zhang2011-numeric-adapted':'分组倍率2；最低有效十进制位数4；低1位；8×8消息',
 'Gort2017-adapted':'γ=1；属性比例1；LSB/MSB范围各3位',
 'DCT2010-relational-adapted':'平均组大小16；8×8 DCT；低3位；中频系数符号编码',
 'Hu2009-numeric-adapted':'γ=1；低3位；可逆密钥流异或分支',
 'Huang2009-cluster-adapted':'4簇；最多100次聚类迭代；末位奇偶编码',
 'Sardroudi2010-adapted':'γ=1；低3位；msb=3；至多1次低位补偿',
 'Zhou2007-BCH-core-adapted':'γ=1；低3位；BCH(7,4)，112编码位',
 'QIM':'量化强度10个整数刻度；CRC16＋3次编码重复',
 'HGW':'配置A；最多16,384个标量位置',
 'NSHGW':'整数刻度1；内部预算10刻度；按数值分组',
 'WATERMILL':'整数刻度1；内部预算10刻度；均衡消息位置',
 'Sion':'搜索16轮；整数刻度1；内部预算10刻度',
 'Shehab':'TS1字段；256分区；64轮搜索；sigmoid斜率8；单值允许变化0.5σ',
 'RCV':'TS2参考、TS1修改；连续8点窗口；每组最多64次构造；保存float64',
 'Ontology-guided':'PTB-XL第7列；单值预算16刻度；保留符号状态约束',
 'Farfoura-PEE':'残差比例0.1；内部预算10刻度',
 'GAHSW':'同字段配对；内部预算10刻度',
 'SCPW':'残差比例0.1；幅值5刻度；宽度32刻度',
 'SDHSW':'4组；内部预算10刻度',
 'Dataset-DWT':'连续8点窗口；系数帧4；比率1.001',
 'DEM-DCT':'64×64高程网格；δ=20刻度；原导出流程限制为1米',
 'ST-Mark':'第0字段；δ=20刻度；原导出流程限制为10刻度',
 'Energy-frequency-NN':'复用1200步训练模型；最多128帧；残差限10刻度',
 'Medical-CP':'复用训练集IG/PSO特征与系数；内部预算10刻度',
 'SelfID':'32位消息；每个整数低3位保存片段及校验信息',
 'SensorStream':'16位消息；每个极值512个候选；最多4个连续位置',
 'ECGMetadata':'每记录1000点；幅度0.5刻度；Hamming(7,4)，56编码位',
 'Li2005-adapted':'T方案；γ=1；ξ=1；τ=0.5；64位接收者指纹'}
AUX={'Medical-CP':'原值等价统计量；训练标签参与特征选择','ECGMetadata':'原始频谱统计量β',
     'ST-Mark':'公开分解参考信息','DEM-DCT':'原始高程网格','Energy-frequency-NN':'共享训练模型',
     'SelfID':'待核验消息用于片段校验；恢复位来自数据','Li2005-adapted':'密钥和接收者ID确定指纹'}

def rng(values,fmt='.6g'):
    lo,hi=min(values),max(values)
    return format(lo,fmt) if lo==hi else format(lo,fmt)+'—'+format(hi,fmt)

def link(p,label='记录'):return f'[{label}]({p})'

def main():
    REPORT.mkdir(parents=True,exist_ok=True);entries=[];messages=[];patterns=[];zeros=[];flat=[]
    for p in sorted(OUT.glob('*/*/summary.json'),key=lambda p:p.parent.name):
        r=audit.read(p);name=r['method'];checks=r['checks']
        group='zero' if r.get('function','').startswith('zero watermark') else ('pattern' if r.get('function') else 'message')
        assert r['status'] in ('zero_ber','native_check_passed'),name
        entry=dict(method=name,dataset=r['dataset'],dataset_name=r['dataset_name'],group=group,
            summary_path=str(p.relative_to(ROOT)),summary_sha256=audit.sha(p),evidence=r['evidence'],
            export_rule=r.get('export_rule','see source and native rule'),parameters=checks[0].get('parameters',{}),
            factory=r.get('factory',checks[0].get('factory_row')),all_checks_pass=True,
            auxiliary_requirement=AUX.get(name,'见辅助文件及原始方法登记；公开ID/字段顺序须保持一致'),
            numeric_parameters_note=PARAMS.get(name,'见参数JSON和证书'))
        if group=='message':
            assert all(c['decoded']['ber']==0 and c['field_constraints_pass'] for c in checks)
            entry.update(message_bits=checks[0]['decoded']['message_bits'],input_shape=checks[0]['shape'],
                flat_shape=checks[0]['flat_shape'],quantum=checks[0]['quantum'],training_std=checks[0]['training_std'],
                output_dtype=checks[0]['output_dtype'],ber_max=max(c['decoded']['ber'] for c in checks))
            if name=='SelfID':entry['parameters']=dict(information_bits=32,low_bits=3,high_word_offset=2**46)
            if name=='SensorStream':entry['parameters']=dict(information_bits=16,trials=512,coarse_width_ticks=64,active_max=4,search_delta_ticks=7,segments='fixed contiguous segments from factory')
            if name=='ECGMetadata':
                side=audit.read(ROOT/checks[0]['side_file']);entry['parameters']=dict(information_bits=32,length=side['length'],power=side['power'],coded_bits=side['coded_bits'],beta_shape=list(np.asarray(side['beta']).shape))
            entry.update(nrmse_min=min(c['nrmse'] for c in checks),nrmse_max=max(c['nrmse'] for c in checks),
                total_nrmse_min=min(c['total_nrmse'] for c in checks),total_nrmse_max=max(c['total_nrmse'] for c in checks),
                max_abs_change_by_field=np.max([c['max_abs_change_by_field'] for c in checks],axis=0),
                modified_fraction_min=min(c['modified_fraction'] for c in checks),modified_fraction_max=max(c['modified_fraction'] for c in checks))
            messages.append((r,entry,p))
        elif group=='pattern':patterns.append((r,entry,p))
        else:zeros.append((r,entry,p))
        entries.append(entry)
        for c in checks:
            flat.append(dict(method=name,dataset=r['dataset'],group=group,repeat=c['repeat'],
                ber=c['decoded'].get('ber') if group=='message' else None,
                native_score=c['decoded'].get('score'),nrmse=c['nrmse'],total_nrmse=c.get('total_nrmse',0),
                modified_fraction=c['modified_fraction'],max_abs_change_by_field=c.get('max_abs_change_by_field',[]),
                field_names=c.get('field_names',[]),parameters=entry['parameters'],
                output=c.get('saved_product',c.get('certificate_file')),source=entry['summary_path']))
    assert len(entries)==40 and len(messages)==29 and len(patterns)==5 and len(zeros)==6
    audit.write(CFG/'configurations.json',dict(version='method-foundations-v1',scope='one supported input/configuration per method; not all dataset combinations or a ranking',
        historical_results_unchanged=True,new_task_evaluation=False,new_robustness=False,methods=entries))
    with (REPORT/'per_repeat_distortion.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader()
        for row in flat:writer.writerow({k:json.dumps(audit.clean(v),ensure_ascii=False) if isinstance(v,(dict,list,np.ndarray)) else v for k,v in row.items()})
    doc=['# RP1：逐方法无攻击恢复基础配置','',
      '本轮目标：为每种方法找到一个输入、参数和数值表示明确的基础配置，并检查保存后的数据能否恢复水印。**29种消息／指纹方法均已取得BER=0的基础配置。** 其中27种复用并重新提取已有成品，RCV和Shehab补充了新配置；其余5种模式／统计检测方法和6种零水印方法按各自功能核验。','',
      '**这不是所有方法共用的一套参数，也不是所有方法在全部数据集上都已成功。** 不同方法的输入、消息量和辅助信息不同，本表不据此排名。这里的BER=0只证明登记配置在已检验输入和消息上正确恢复，不表示低扰动、抗攻击或用途保持均已满足。','',
      '## 1. 本轮如何核查','',
      '- 每种消息方法检查3组已固定密钥／消息的保存文件；直接比较完整恢复消息，未恢复位也计入错误。没有缩短原有消息，也没有更换失败密钥后只保留成功结果。',
      '- 复用成功历史配置属于回顾性选择，不称为新的独立验证。Ontology复用此前按开发数据选定的配置；RCV、Shehab固定新配置后使用验证输入和3组预先生成的凭据。它们仍只覆盖各自一个输入。',
      '- 新修复配置不在嵌入结束后裁剪到旧预算。保留字段取值和整数类型约束，记录实际扰动。已有成功成品保留原数值表示与导出处理，表中不把它们冒称为未裁剪结果。',
      '- 保存文件、辅助信息、实际输入和代码保留校验值；复核脚本只提取和计算误差，不重新嵌入，不训练任务模型。','',
      '## 2. 扰动如何计算','',
      '令X为原始输入，R为实际送入水印方法的表示还原到原始单位后的数组，Y为保存后重新读取的数据；n为数值行数，d为字段数，σ_j为训练集第j字段的标准差。RCV和Shehab的新配置直接使用原始浮点输入，因此R=X；TabularMark和MomentCorr仍使用既有表示作为输入，但保留连续数值输出。','',
      r'$$\mathrm{BER}=\frac{1}{L}\sum_{k=1}^{L}\mathbf{1}[\hat w_k\ne w_k]$$','',
      r'$$\mathrm{NRMSE}_{wm}=\sqrt{\frac{1}{nd}\sum_{i,j}\left(\frac{Y_{ij}-R_{ij}}{\sigma_j}\right)^2},\qquad \mathrm{NRMSE}_{total}=\sqrt{\frac{1}{nd}\sum_{i,j}\left(\frac{Y_{ij}-X_{ij}}{\sigma_j}\right)^2}$$','',
      r'$$\Delta_{\max,j}=\max_i|Y_{ij}-R_{ij}|,\qquad f_{modify}=\frac{\#\{(i,j):Y_{ij}\ne R_{ij}\}}{nd}$$','',
      'NRMSE按本次完整输入的全部字段计算，未修改字段也在分母中；因此不能把它直接解释成被修改字段的相对误差。最大变化量逐字段用原始单位保存，修改比例采用数值精确不等。零方差字段单独记录，归一化分母暂取1，不把该约定当作领域容差。逐次CSV同时保留水印扰动与“数值表示＋水印”的总扰动。','',
      '## 3. 29种消息／指纹方法的基础配置','',
      '“规模”为数值行×字段数，保留原记录／时间／空间形状的映射；不是把所有输入都当作互相独立的表格行。“修改%”和NRMSE给出3组凭据的范围。完整参数、量化步长、文件位置见配置JSON。','',
      '| 方法 | 输入 | 数值规模 | 消息位数 | 关键配置 | 保存后BER | 水印NRMSE | 修改% |',
      '|---|---|---:|---:|---|---:|---:|---:|']
    for r,e,p in messages:
        c=r['checks'];shape='×'.join(map(str,e['flat_shape']))
        doc.append(f"| {r['method']} | {r['dataset_name']} ({r['dataset']}) | {shape} | {e['message_bits']} | {PARAMS[r['method']]} | 0 | {rng([x['nrmse'] for x in c])} | {rng([100*x['modified_fraction'] for x in c],'.4g')} |")
    doc += ['', '原表中的整数刻度是当前实现的数值表示单位，不等于数据采集精度。实际物理变化还取决于各字段量化步长，不能仅比较“10刻度”和“16刻度”。','',
      '### 3.1 最大变化量和辅助信息','',
      '下表选取各配置中最大变化量最大的字段作直观展示；所有字段的向量均在JSON/CSV中。不同字段单位不同，此列不作跨数据集排名。辅助文件字节数不包括原始数据、公共ID或共享模型；空JSON文件也有字节数。','',
      '| 方法 | 最大变化量：字段与原始单位数值 | 辅助文件字节数 | 额外要求／配置记录 |','|---|---|---:|---|']
    for r,e,p in messages:
        c=r['checks'];v=np.asarray(e['max_abs_change_by_field']);j=int(np.argmax(v));field=c[0]['field_names'][j]
        doc.append(f"| {r['method']} | {field}: {v[j]:.8g} | {rng([x['side_bytes'] for x in c],'.0f')} | {AUX.get(r['method'],'密钥、字段/位置映射及登记的辅助文件')}；{link(p)} |")
    doc += ['', '## 4. 原来缺少成功配置的方法，如何解决','',
      '| 方法 | 已确认的问题 | 本轮处理 | 代价与限制 |','|---|---|---|---|',
      '| RCV | 原算法产生连续数值，但整数表示接口与后续舍入会改变解码所用的统计量 | 保留原分组、回归和正交补偿；以浮点数值计算并保存float64；未修改位置直接保留原值 | 此输入不施加原10刻度上限；必须报告实际变化；不能据此声称耐舍入 |',
      '| Shehab | 小扰动范围下，两类分区的尾部比例难以分离；增加搜索轮数本身不足以解决 | 使用论文的优化与尾部比例判定结构；显式设置归一化、sigmoid斜率8、256分区、最多64轮及0.5σ的单值变化范围 | 当前是有明确改动说明的数值适配；不是作者代码复现，也未证明该扰动最小 |',
      '| Ontology-guided | 旧统一设置下允许区间不足以完成当前循环量化编码 | 复用PTB-XL第7字段、16刻度的成功配置，重新检查成品 | 该配置有更大的预算；不能沿用旧配置的任务结果 |','',
      'RCV的新配置：NRMSE为0.00357546—0.00360531；TS1最大变化0.315227—0.402662；保存后的BER均为0。对**同一批新成品**额外执行原整数刻度舍入，BER变为0.484375—0.546875。这是表示处理破坏恢复的直接证据。部分8点窗口仍无法构造目标位，但其他窗口提供的重复投票足以恢复64位消息；不能把完整消息恢复误写成每个窗口都成功。','',
      'Shehab的新配置：NRMSE为0.216502—0.218886；TS1最大变化3.870294，恰为训练标准差的0.5倍；其余字段未修改。相比RCV，扰动明显更大。开发输入中，允许范围0.1σ、0.25σ时BER分别为0.546875、0.34375；0.5σ时达到0，随后锁定此配置验证。**这里完成的是恢复正确性，不是低扰动最优配置。**','',
      'Shehab机制核查依据：'+link(ROOT/'baselines_paper/Watermarking Relational Databases Using Optimization Based Techniques.pdf','原论文')+'第5.1、5.3、6节。原文区分优化目标的sigmoid近似与解码使用的尾部比例，并允许设置近似斜率和应用约束。本适配保留这一区分，另行声明SHA256分区、归一化和坐标搜索实现。','',
      '## 5. 其他11种方法，按原有功能核验','',
      '这些方法不能统一写成“任意消息BER=0”。AK仍然嵌入并检测由密钥确定的位模式；当前接口没有任意外部消息，不能把它说成“不能检测水印”。零水印的外部消息或特征也不能当成向数据内嵌入的消息。','',
      '| 方法 | 输入 | 本轮核验量 | 实际结果 | 水印NRMSE |','|---|---|---|---|---:|']
    labels={'AK':'密钥位模式匹配及z分数','B2Mark':'原生检测分数','PKF':'原生检测分数','TabularMark':'绿色区间比例；z分数','MomentCorr':'最小字段相关值'}
    for r,e,p in patterns:
        c=r['checks'];scores=rng([x['decoded']['score'] for x in c]);t=c[0]['threshold']
        result=('绿色区间比例=1；z='+scores) if r['method']=='TabularMark' else f'分数 {scores}；判定值 {t:.6g}'
        doc.append(f"| {r['method']} | {r['dataset_name']} | {labels[r['method']]} | {result} | {rng([x['nrmse'] for x in c])} |")
    for r,e,p in zeros:
        c=r['checks'];doc.append(f"| {r['method']} | {r['dataset_name']} | 原值＋证书核验 | 原值未修改，核验成立；证书 {rng([x['certificate_bytes'] for x in c],'.0f')} 字节 | 0 |")
    doc += ['',
      'TabularMark和MomentCorr补充了不经整数舍入、预算裁剪的保存配置。TabularMark固定p=10、nw=1000、k=500，需要对齐的原始数据；这里只检查所选数值能否保留绿色区间信息，不另设新统计判定值。MomentCorr保留现有相关目标0.005、512次优化，当前实现要求最小相关值大于0.0025。两者本轮均不新增负例实验，不宣称完成新配置的误接受率标定。其余3种复用原判定设置和成品，6种零水印重新读取证书核验原数据。','',
      '## 6. 这些配置怎样用于下一步','',
      '1. 用本表作为各方法“能正确运行”的起点；在同一数据集比较前，仍需确定共同输入、消息量、辅助信息和预算，不能直接混合本表排名。',
      '2. 优先为RCV、Shehab、Ontology以及两种连续数值检测配置补算用途变化，复用本轮保存成品。Shehab的高扰动尤其需要评价；不能只看BER=0。',
      '3. 再由这些基础配置降低预算或调整间隔，研究恢复、扰动与用途影响的权衡。某个数据集仍失败时，分别检查数值表示、有效分组、消息位置覆盖和字段约束，不再一律归因于方法本身。','',
      '## 7. 文件和复核命令','',
      '- '+link(CFG/'configurations.json','逐方法配置JSON')+'：40种方法的参数、输入、证据来源及摘要校验值。',
      '- '+link(REPORT/'per_repeat_distortion.csv','逐次误差与恢复结果CSV')+'：实际扰动、总扰动、字段最大变化量和成品位置。',
      '- '+link(OUT/'verification.json','独立读取复核结果')+'：重新读取保存文件后逐项检查。',
      '- '+link(ROOT/'src/watermark/benchmark/recovery_foundations_v1.py','RCV和Shehab数值适配实现')+'。','',
      '```bash','cd /home/gaoyutao/OISSTv2','.venv/bin/python scripts/rp1/verify_method_foundations_v1.py',
      '# 仅核验指定方法，不重新嵌入','.venv/bin/python scripts/rp1/verify_method_foundations_v1.py --method Shehab','```','',
      '原历史实验和排名不覆盖。本轮新增的配置与成品单独保存；文档中的成功只限于列出的输入与实现版本。','']
    (ROOT/'docs/RP1_Method_Recovery_Foundations.md').write_text('\n'.join(doc))
    audit.write(REPORT/'summary.json',dict(message_methods=len(messages),message_zero_ber=len(messages),pattern_methods=len(patterns),zero_methods=len(zeros),
        historical_message_methods_redecoded=27,new_message_methods=2,new_pattern_methods=2,total_method_configurations=len(entries),
        new_method_parameters_not_yet_task_evaluated=['RCV','Shehab','TabularMark','MomentCorr'],
        prior_updated_configuration_not_yet_task_evaluated=['Ontology-guided']))
    print('WROTE',len(entries),'method configurations')

if __name__=='__main__':main()
