"""Read saved results/configurations and write separate review tables. No experiment imports."""
from pathlib import Path
import csv, json, hashlib, html, os
from collections import Counter, defaultdict
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment

R = Path(__file__).resolve().parents[2]
O = R / 'reports/rp1_results_parameters_20261122_v1'
SOURCES = {}
def read(p):
    p = R / p
    b = p.read_bytes()
    SOURCES[str(p.relative_to(R))] = hashlib.sha256(b).hexdigest()
    if p.suffix == '.csv':
        return list(csv.DictReader(b.decode('utf-8-sig').splitlines()))
    return json.loads(b.decode('utf-8-sig'))

def save(name, obj):
    (O/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

def number(v):
    if v is None or v == '': return None
    return float(v)

def method(v):
    return {'QIM（分组版）':'QIM', 'Farfoura-rowwise':'Farfoura', 'Farfoura-PEE':'Farfoura'}.get(v, v)

def dataset(v):
    if v.startswith('Electricity') or v == 'electricity': return 'Electricity'
    if v.startswith('Tourism') or v == 'tourism': return 'Tourism'
    if '重建' in v or '周海温' in v or v == 'sst': return '周海温'
    return {'dry_bean':'Dry Bean','htru2':'HTRU2'}.get(v,v)

def headers(rows): return list(dict.fromkeys(k for x in rows for k in x))
def export(name, rows):
    if not rows: return
    with (O/(name+'.csv')).open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f,fieldnames=headers(rows));w.writeheader();w.writerows(rows)

O.mkdir(parents=True, exist_ok=True)
archive_path='reports/rp1_three_tables_20261119_v25/三表内容与汇总.json'
sheets=read(archive_path)['sheets']
tasks=read('configs/rp1/research_three_tables_v25.json')['tasks']
registered=read('papers/dsit2026/evidence/comparison_20261117/classification_conditions.json')
conditions=[]
utilities=[]
raw_class={}
scpw=read('reports/rp1_k1_scpw_20261115_v8/SCPW_条件结果.csv')

def protection(ds, st, m, impl, a, bits, ber, distortion, admitted, src, region='', incomplete=False, constraint='通过', note=''):
    status='通过' if admitted else '原生嵌入未完成' if incomplete else '无攻击BER非零' if ber is not None and ber > 0 else '待核对'
    return {'数据集':ds,'用途阶段':st,'区域':region,'算法':method(m),'实现版本':impl,'强度α':a,
            '原始信息位数':bits,'无攻击BER':ber,'NRMSE':distortion,'字段与预算检查':constraint,
            '保护检查结果':status,'用途评价':'已完成' if admitted else '不纳入',
            '保护记录':src,'说明':note}

for c in registered:
    src=c['source'];m=method(c['method']);ds=c['dataset'];st=c['stage'];a=c['alpha']
    if m=='SCPW':
        v=next(x for x in scpw if x['数据集']==ds and x['阶段']==st and float(x['强度α'])==a)
        p=protection(ds,st,m,'SCPW-k1-v8',a,64,float(v['无攻击BER']),float(v['NRMSE']),c['admitted'],src,
                     incomplete=v['用途评价'].startswith('跳过'),note='未完成嵌入记录：'+v['未完成嵌入记录'])
    elif m=='Farfoura':
        read(src)
        p=protection(ds,st,m,'Farfoura-rowwise64-v2',a,64,0,None,True,src,
                     note='逐记录修正版；保护证据见该汇总的protection_source。')
    else:
        v=read(src);raw_class[src]=v;checks=v['input_checks'];rec=v['recovery']
        assert checks['constraints_pass'] and checks['budget_pass']
        p=protection(ds,st,m,v['method'],a,rec['information_bits'],rec['ber'],checks.get('nrmse_all_fields_train_sd'),c['admitted'],src)
    conditions.append(p)

completion=read('reports/rp1_farfoura_classification_completion_20261117_v1/summary.json')
for c in completion['conditions']:
    src=f"reports/rp1_farfoura_classification_completion_20261117_v1/{c['dataset']}/{c['stage']}/result.json"
    v=read(src);raw_class[src]=v
    conditions.append(protection(dataset(c['dataset']),c['stage'],'Farfoura',c['method'],c['alpha'],c['recovery']['information_bits'],c['recovery']['ber'],c['budget']['nrmse'],True,src))

stage_cn={'模型输入用途':'S1','训练用途':'S2','领域计算用途':'S3'}
for x in sheets['588项分类判定']:
    if x['实现版本']=='Farfoura-PEE-k1-v7': continue
    ds=x['数据集'];st=stage_cn[x['用途场景']];m=method(x['算法']);a=x['强度α']
    cp=next(p for p in conditions if (p['数据集'],p['用途阶段'],p['算法'],p['强度α'])==(ds,st,m,a))
    assert cp['保护检查结果']=='通过'
    utilities.append({'数据集':ds,'用途阶段':st,'区域':'','算法':m,'实现版本':x['实现版本'],'强度α':a,'模型或程序':x['模型'],
        '性能指标':'宏F1下降（百分点）','性能变化':x['宏F1下降（百分点）'],
        '输出指标':'类别改变率（%）','输出变化':x['U08类别改变率（%）'],
        '改变数量':x['分类标签改变数'],'评分单元数':x['评价样本数'],'结果来源':x['来源'], '转换对照':'见原条件记录；总影响不扣除转换影响'})

# Preserve Electricity and use only ETS for current Tourism utility.
for x in sheets['历史DeepAR144条件']:
    if x['数据集']!='electricity': continue
    p=protection('Electricity',x['用途'],x['算法'],x['实现'],x['α'],x['信息位数'],x['BER'],x['NRMSE'],x['用途状态']=='完成',x['来源'])
    conditions.append(p)
    if p['保护检查结果']=='通过':
        utilities.append({'数据集':'Electricity','用途阶段':x['用途'],'区域':'','算法':x['算法'],'实现版本':x['实现'],'强度α':x['α'],'模型或程序':'DeepAR',
            '性能指标':'RMSE相对变化（%）','性能变化':x['RMSE相对增加（%）'],'输出指标':'预测输出变化RMSE（原始单位）','输出变化':None,
            '改变数量':None,'评分单元数':321,'结果来源':x['来源'],'转换对照':x['转换贡献（百分点）']})

forecast_detail=read('papers/dsit2026/evidence/coverage_20261117/forecast_conditions.json')
for u in utilities:
    if u['数据集']=='Electricity':
        x=next(x for x in forecast_detail if x['数据集']=='electricity' and (x['用途'],x['算法'],x['α'])==(u['用途阶段'],u['算法'],u['强度α']))
        u['输出变化']=x.get('Output_RMSE')

ets_config=read('configs/rp1/tourism_ets_utility_v1.json')
for x in ets_config['methods']:
    v=read(x['protection'])
    # A single saved watermarked history is shared across both ETS scenarios.
    match=next((q for q in sheets['Tourism ETS主实验30项'] if q['方法']==x['method']),None)
    for st in ['S1','S2']:
        conditions.append(protection('Tourism',st,x['method'],x['implementation'],x['alpha'],x['information_bits'],x['ber'],
            match['NRMSE'] if match else v.get('nrmse'),x['eligible'],x['protection'],
            note='ETS两种用途共用此保护记录；按保护记录去重计数。'))
for x in sheets['Tourism ETS主实验30项']:
    impl=next(m['implementation'] for m in ets_config['methods'] if m['method']==x['方法'])
    utilities.append({'数据集':'Tourism','用途阶段':x['阶段'],'区域':'','算法':x['方法'],'实现版本':impl,'强度α':x['α'],'模型或程序':'ETS',
        '性能指标':'RMSE相对变化（%）','性能变化':x['RMSE相对增加（%）'],'输出指标':'预测输出变化RMSE（原始单位）','输出变化':x['预测输出RMSE'],
        '改变数量':None,'评分单元数':366,'结果来源':'reports/rp1_tourism_ets_utility_20261119_v1/用途结果.json','转换对照':x['转换影响（百分点）']})

for title,ds,st in [('重建全部36条件','周海温','S1'),('热浪完整用途判定','日海温','S3')]:
    for x in sheets[title]:
        ok=x['用途状态']=='完成';region=x.get('区域','')
        conditions.append(protection(ds,st,x['算法'],x['实现'],x['α'],x['信息位数'],x['BER'],x['NRMSE'],ok,x['来源'],region=region,
                                     note='字段和预算状态沿用当前汇总及对应冻结记录。'))
        if not ok: continue
        utilities.append({'数据集':ds,'用途阶段':st,'区域':region,'算法':x['算法'],'实现版本':x['实现'],'强度α':x['α'],'模型或程序':'POD重建' if st=='S1' else 'MHW识别',
            '性能指标':'RMSE相对变化（%）' if st=='S1' else '不适用：无独立事件真值',
            '性能变化':x.get('RMSE相对增加（%）'),
            '输出指标':'重建输出变化RMSE（℃）' if st=='S1' else '事件成员格点日改变率（%）',
            '输出变化':x.get('输出变化RMSE（℃）') if st=='S1' else x['改变率（%）'],
            '改变数量':x.get('改变格点日'),'评分单元数':x.get('评分格点日'),
            '结果来源':x['来源'],'转换对照':x.get('转换贡献（百分点）',x.get('转换改变格点日'))})

zero=[]
for f,select in [('reports/rp1_k1_remaining_20261115_v7/run_summary.json',lambda x: x['method'].startswith(('CuiXu','Zhao'))),
                 ('reports/rp1_k1_phimark_20261115_v9/run_summary.json',lambda x:True),
                 ('reports/rp1_phimark_task_expansion_20261117_v1/run_summary.json',lambda x:True)]:
    for x in read(f)['conditions']:
        if not select(x):continue
        ds=dataset(x['dataset']);m='PhiMark' if 'phimark_task' in f else x['method'].split('-k1')[0]
        if ds not in ['Dry Bean','HTRU2','Electricity','Tourism','周海温']:ds='日海温'
        note='数值不变，复用对应原始输入的用途结果；不计为修改型用途评分。'
        if ds=='Tourism':note='历史DeepAR任务注册。ETS采用完整历史；注册范围对应关系尚未在本表核验，不计为新增ETS注册或用途实验。'
        zero.append({'算法':m,'数据集':ds,'用途阶段':x['stage'],'注册条件':x.get('condition',''),
            '原始信息位数':32,'无攻击BER':x['recovery']['ber'],'修改单元数':x.get('modified_cells',x.get('input_checks',{}).get('modified_cells')),
            '登记信息净字节':x.get('auxiliary',{}).get('net_code_bytes'),'结果来源':f,'说明':note})

methods=['QIM','Li-T','ATBaM','Li2005','Zhang2011','Gort2017','Huang2009','DCT2010','WATERMILL','NSHGW','Dataset-DWT','Farfoura','Sion','Shehab','HGW','SDHSW','Hu2009','Zhou2007','Sardroudi2010','SelfID','GAHSW','Medical-CP','SCPW']
assert set(p['算法'] for p in conditions)==set(methods)
assert len(zero)==21
assert len(conditions)==548  # ETS has 40 scenario links to 20 unique protection records.
assert len(utilities)==791  # 552 classification + 61 Electricity + 30 ETS + 30 POD + 118 MHW.
assert sum(p['保护检查结果']=='通过' for p in conditions if p['数据集'] in ['Dry Bean','HTRU2'])==184
assert len({(p['数据集'],p['用途阶段'],p['区域'],p['算法'],p['强度α']) for p in conditions})==len(conditions)
assert len({(u['数据集'],u['用途阶段'],u['区域'],u['算法'],u['强度α'],u['模型或程序']) for u in utilities})==len(utilities)
assert all(u['性能变化'] is not None or u['数据集']=='日海温' for u in utilities)

overview=[]
for ds in ['Dry Bean','HTRU2','Electricity','Tourism','周海温','日海温']:
    pp=[p for p in conditions if p['数据集']==ds]; uu=[u for u in utilities if u['数据集']==ds]
    count=len(pp)//2 if ds=='Tourism' else len(pp)
    passed=sum(p['保护检查结果']=='通过' for p in pp)//(2 if ds=='Tourism' else 1)
    errs=sum(p['保护检查结果']=='无攻击BER非零' for p in pp)//(2 if ds=='Tourism' else 1)
    inc=sum(p['保护检查结果']=='原生嵌入未完成' for p in pp)
    overview.append({'数据集':ds,'任务':{'Dry Bean':'豆类品种分类','HTRU2':'脉冲星候选分类','Electricity':'168小时负荷预测','Tourism':'24个月需求预测','周海温':'稀疏观测海温场重建','日海温':'海洋热浪识别'}[ds],
        '用途阶段':'、'.join(sorted(set(p['用途阶段'] for p in pp))),'修改型算法数':len(set(p['算法'] for p in pp)),
        '保护条件数':count,'保护检查通过数':passed,'无攻击误码条件数':errs,'嵌入未完成条件数':inc,
        '用途评分数':len(uu),'统计说明':'20份载体供S1/S2共用，30项用途评分。' if ds=='Tourism' else '每个通过条件分别评价3个分类器。' if ds in ['Dry Bean','HTRU2'] else '日海温按4个海区分别计条件。' if ds=='日海温' else '一条件对应一项用途评分。'})

# Parameter descriptions: edit prose, preserve the registered values and qualifications.
param=[]
def add(m, scope, values, origin, reason, gap, src):
    param.append({'算法或项目':m,'适用范围':scope,'当前参数设置':values,'依据类型':origin,'已有依据及采用理由':reason,'仍需补充的依据':gap,'配置或审查来源':src})

audit_path='configs/rp1/htru2_parameter_audit_v1.json'
audit=read(audit_path)
for x in audit['rows']:
    mid=x['method']; label=next((m for m in sorted(methods+['CuiXu2020','Zhao2024-RSD','PhiMark'],key=len,reverse=True) if mid.startswith(m)),None)
    if label is None or label=='Farfoura':continue
    add(label,'HTRU2固定配置；不直接套用其他任务',x['parameters'],'既有参数审查；原文机制与项目适配分别登记',x['origin'],
        x['action'].replace('全0曲线','BER全为0的曲线'),audit_path)

v5path='configs/rp1/k1_extensions_v5.json';v5=read(v5path)
v7path='configs/rp1/k1_remaining_v7.json';v7=read(v7path)
for label,key in [('Sion','Sion-k1-v7'),('Shehab','Shehab-k1-v7'),('Medical-CP','Medical-CP-k1-v7'),('Zhou2007','Zhou2007-k1-v7'),('Sardroudi2010','Sardroudi2010-k1-v7')]:
    x=v7['numeric_adaptation'][key]
    add(label,'Dry Bean、HTRU2分类',x['evidence']+f" 格距除数={x['quantum_divisor']}；原始信息位数={x['information_bits']}。",'原生机制＋预登记数值适配',
        '已登记实现、预算和原生提取字段；引用来源：'+x['source'],
        '当前记录能说明如何执行，尚不能证明搜索规模或其他工程取值最优。原文具体取值的逐项对应仍需补齐。',v7path)
x=v5['numeric_adaptation']['Zhang2011-lattice64-v1']
add('Zhang2011','Dry Bean、HTRU2分类','N=2；epsilon=1；有效数字至少4位；格距除数1.5。','原文参数记录＋预算推导',x['evidence']+' '+x['bound'],
    '整数格有效数字解释为项目适配；尚无该参数的独立敏感性结论。',v5path)
farpath='configs/rp1/farfoura_classification_completion_20261117_v1.json';far=read(farpath)
add('Farfoura','当前逐记录分类修正版','γ='+str(far['gamma'])+'；α='+str(far['alpha'])+'；budget_ticks='+str(far['budget_ticks'])+'；'+str(far['quantum']),
    '逐记录适配配置＋预算推导','每条入选记录按原生规则选择属性；HTRU2 S1复用既有修正版，另外3条件单独登记。',
    'γ=1属于当前配置，不代表通用推荐；旧Farfoura-PEE版本退出当前比较。',farpath)
dwpath='configs/rp1/task_supplement_v1.json';dw=read(dwpath)
add('Dataset-DWT','预测与海温任务','连续8个样本；Haar一级分解；每次消息位嵌入使用2个近似系数；仅使用完整合格窗口。',
    '固定任务适配','配置登记真实连续窗口、固定边界、不使用Barker同步；保留符号和原生浮点输出，不额外取整或投影。',
    '窗口长度与分解层数缺少本项目敏感性分析；不同任务的具体尺度须查对应条件参数。',dwpath)
assert len(param)==26, len(param)

# Humanizer-zh editorial pass: distinguish configured values, derived values,
# and optimization results; retain qualifications without old action wording.
edited={
 'QIM':('全部候选单元均分64组；每组承载1个原始信息位；按归一化距离分数汇总判决。','量化公式有原文依据；64组与当前64位消息对应。全候选覆盖和组内汇聚采用项目登记适配。','全覆盖配置的原生冗余较高。需要分析覆盖与保护、用途的关系，不能称为原论文默认配置。'),
 'Li-T':('γ=1、ξ=1、τ=0.5；每条记录选择1个单元。','T分支采用原文机制；γ=1使当前3580条记录全部参与，平均每位约56个嵌入位置。','当前覆盖水平尚无最优性依据；原文其他数据规模下的γ不能直接照搬。'),
 'ATBaM':('γ=1、ε=3；Arnold变换5次；8×8消息；固定1个候选字段。','原文支持记录抽样和Arnold变换；γ、消息尺寸及固定字段是项目预设。','当前平均每位55.94个嵌入位置，高于既有审查所引原文实验约5.44个。仍需区分覆盖增加与算法机制对抗删除结果的影响。'),
 'Li2005':('γ=1、ξ=1、τ=0.5；每条记录选择1个单元。','基本消息分支有原文依据；64位外部消息、整数格和稳定记录ID为项目适配。','当前平均每位55.94个嵌入位置。原文另一任务中的重复量50只能作背景，不能据此认定当前参数最优。'),
 'Gort2017':('γ=1、属性选择因子=1；最高有效位与最低有效位范围均为3。','多属性机制来自作者学位论文；两个选择因子均1属于高覆盖设置。','需分析多属性覆盖带来的影响，不能将更多嵌入位置产生的收益全部归于判决方法。'),
 'Huang2009':('簇数k=4；最多100轮；按簇大小分配64位；阈值0。','聚类框架有原文依据；Lloyd迭代、消息分配和归一化采用冻结工程定义。','需补充簇数与迭代上限的选取依据；删除后重新聚类也会改变消息恢复过程。'),
 'DCT2010':('HTRU2实例为224组、平均16行；8×8矩阵；15个系数；低3位。','DCT框架有来源；组数随当前载体规模确定，填充、系数集合和回写规则为登记适配。','需区分由数据规模确定的组数与主动选择的组大小；登记位置数不等于独立消息恢复证据数。'),
 'WATERMILL':('Pairing分支；每列最多128对；平衡分配消息位。','配对机制有来源；128对上限、消息映射和整数格为本地设置。','128对上限缺少参数比较依据；配对恢复依赖两个成员共同保留，不能按独立单元计算有效冗余。'),
 'GAHSW':('同记录3组属性对；遗传算法12个体×8代；64个消息组。','原生核心结合真实属性对；种群、代数与候选范围在执行前登记。','种群与代数尚无敏感性结论；选列、跳过标记和原始ID均属于接收端条件。'),
 'HGW':('全部21480个候选单元；64组；profile A；记录ID与字段共同构造主键。','全部候选参与，未沿用旧16384单元上限；使用已有HGW核心与主键适配。','未保存有效峰值贡献的逐位计数，不能用21480/64代替实际冗余。'),
 'NSHGW':('全部候选单元均衡分64组；中点预测；相邻空直方图箱；原始ID定位。','原生峰值与空箱机制结合登记分组规则；删除后的接收器已有修正记录。','候选数量不等于有效判决贡献数。需结合已保存的消息位覆盖解释参数效果。'),
 'SDHSW':('相邻2行×2列；4组、2层；最低峰频数2；按原置乱关系定位。','双层框架采用表格适配；相邻关系是表的组织规则，不表示物理邻接。','需解释4组及峰频阈值的选择；恢复依赖成对记录和完整预测结构。'),
 'Hu2009':('γ=1、ε=3；8×8消息；保留原生解密和平票判决。','原文图像消息分支结合64位随机消息、整数格和密钥流异或适配。','原文图像可识别或检测比率不等于本项目BER；当前全覆盖配置的参数依据仍需补充。'),
 'SelfID':('32个原始信息位；3个低位包含原生校验与消息；使用全部候选。','保留原生校验机制；32位为当前登记消息长度。','高位重复值会影响有效证据；不能按候选数量估算独立冗余，也不能与64位配置直接作等负载排名。'),
 'SCPW':('选择除数1；每组3位、末组1位；遗传算法80个体×200代；HTRU2保留7位小数。','原文流程已有复现记录；全部记录、真实X/Y属性对、digits_only定位和精度为任务适配。','需补充字段、精度和采样上限对完整嵌入的影响；记录数除以消息长度不代表真实逐位贡献。'),
 'CuiXu2020':('32位统计特征，与消息异或后注册。','现有零水印适配；既有审查发现HTRU2原始特征全为0，登记掩码等于消息。','低BER不能单独证明对数据变化的鉴别能力；此退化情况单列解释。'),
 'Zhao2024-RSD':('32个原始信息位；数值字符序列证书；保留原生长度检查。','使用原生RSD流程的数值字符适配；辅助证书包含原值等价信息。','攻击导致字符长度变化时可能全部擦除，需与一般纠错效果区分；接收端存储条件须单列。'),
 'PhiMark':('32位；固定源码遗传算法；HTRU2 S1搜索得到476个分区，每区登记32位。','476是该载体的搜索结果，不是统一预设值；依据固定公开源码提交，完整论文尚未取得。','应区分搜索范围与搜索结果；分区绑定不等于修改型嵌入冗余，不能据此作同类配置排名。')}
for x in param:
    m=x['算法或项目']
    if m in edited:
        x['当前参数设置'],x['已有依据及采用理由'],x['仍需补充的依据']=edited[m]
        x['适用范围']='HTRU2、S1、α=0.01的既有审查实例' if m not in ['CuiXu2020','Zhao2024-RSD','PhiMark'] else 'HTRU2、S1零水印注册实例；无α网格'
    if m=='Farfoura':
        x['当前参数设置']='γ=1；α=0.01；原生改动上限10格；量化步长q=α×原始训练集标准差/10.5。'
    if m=='Medical-CP':
        x['当前参数设置']='仅用原始训练数据及标签拟合信息增益（IG）与粒子群优化（PSO）参数；16粒子×24轮，固定512条训练样本；量化步长除数10.5，64个原始信息位；辅助信息含原值等价信息。'
        x['仍需补充的依据']='种群规模、迭代次数及512条训练样本的预算依据仍需补充；每数据集、强度拟合一次，S1/S2复用。'
    if m=='Shehab':
        x['当前参数设置']='连续数值；第一候选字段；全部记录、128个分区，每区至少10条；sigmoid斜率8，搜索64轮；64个原始信息位，失真预算直接约束优化范围。'
    if m in ['Zhou2007','Sardroudi2010']:
        x['仍需补充的依据']='保留原生图像恢复步骤；需要解释随机比特消息与图像结构先验的适配关系，不按BER结果关闭恢复步骤。'
param.sort(key=lambda x:(methods+['CuiXu2020','Zhao2024-RSD','PhiMark']).index(x['算法或项目']))

common=[]
def commonrow(name,value,basis,gap,src):
    common.append({'参数或规则':name,'当前设置':value,'已有依据':basis,'待补问题':gap,'来源':src})
basepath='configs/rp1/k1_watermark_utility_v1.json';read(basepath)
v4path='configs/rp1/k1_extensions_v4.json';read(v4path)
commonrow('失真预算α','分类主要为0.001、0.01、0.05；其他任务部分算法仅0.01，Tourism ETS仅0.01。','预设比较档位；逐单元改动上限为α×固定参考标准差。','三档强度不是领域合格线，也没有证明0.01最优。',basepath)
commonrow('整数格量化步长q','Li-T、Li2005除数1.5；ATBaM除数4.5；其他算法逐项登记。','转换至整数格最多引入0.5q误差，再叠加原生最大修改量，确定总改动上界。','该推导解释如何满足预算，不能替代对α取值的论证。',v4path)
commonrow('消息长度','多数修改型64位；SelfID和当前零水印32位。','固定原始信息位；保留算法原生纠错编码，不额外添加项目编码。','32位与64位不作为相同负载排名；选定长度不等于最大可嵌入容量。',v7path)
commonrow('载体字段与记录','分类按预登记字段约束选列；时序与海温保持时间、坐标、标签和任务目标。','字段约束及任务输入范围先于结果确定。','候选单元数、实际修改数和有效恢复证据数不同；不能互相替代。',basepath)
commonrow('原生提取与用途评价条件','无攻击BER=0、字段及预算检查通过；SCPW还要求原生嵌入完成。','提取器使用声明的接收端信息；真实消息仅用于独立评分，擦除位计误码。','通过条件表示可以开展用途评价，不表示达到业务误差要求。','configs/rp1/k1_remaining_v7.json')
commonrow('攻击类型与强度','HTRU2：删除10档、噪声7档、量化7档、连续截取9档。','沿用已完成的33项攻击；mBER先在各攻击内平均，再对4类等权平均。','攻击证据集中于HTRU2、α=0.01，不推广为其他数据或强度下的结论。','configs/rp1/htru2_mber_v1.json')
commonrow('随机性与重复次数','固定消息、密钥、数据划分和随机种子；每条件一次。','固定配置，保存产物，已完成条件直接复用。','单次结果不表述为成功概率，不据测试成绩扩大参数网格。',v7path)
scpath='configs/rp1/k1_scpw_v8.json';read(scpath)
commonrow('SCPW采样尺度','σR=α×原始训练集X标准差/6；每记录最多10000候选。','配置以六倍标准差预留尺度，输出不裁剪，最终逐值检查预算。','高斯采样尺度不是严格的最大误差界；采样上限可能导致嵌入不完整。',scpath)
phipath='configs/rp1/k1_phimark_v9.json';phi=read(phipath)
commonrow('PhiMark遗传算法','种群50；最多100000代；Jenetics 4.3.0；固定种子、串行执行。','固定公开源码目标与算子；按原生目标选择参数，不按BER重选。','已取得源码，完整论文正文未取得；不能称为论文公式已全面核对。',phipath)
for x in common:
    if x['来源'] not in SOURCES:read(x['来源'])

task_params=[]
for t in tasks:
    cfg=read(t['source'])
    task_params.append({'数据集':t['dataset'],'用途':t['scene'],'模型或程序':t['model'],
        '水印修改范围':t['watermark'],'评价参照':t['comparison_reference'],'配置来源':t['source']})
model_basis=[
 {'模型或程序':'LR、HGB、RBF-SVM','参数选择依据':'每个模型族按原始开发集宏F1选择；并列取最小候选编号，不合并开发集重训。','待补问题':'候选范围的来源需与任务配置对应；不按水印测试集成绩重新选参。','来源':'configs/rp1/k1_execution_v1.json'},
 {'模型或程序':'Electricity / DeepAR','参数选择依据':'按Monash论文该数据集Mean RMSE选择模型；上下文30、预测168步，其余采用固定版本作者调用设置。','待补问题':'作者参数可作为复现依据，不代表本项目数据上的最优配置。','来源':'configs/rp1/k2_deepar_v4_gpu.json'},
 {'模型或程序':'Tourism / ETS','参数选择依据':'固定forecast 8.12作者实现；季节周期12、预测24个月；训练期原生自动模型选择。','待补问题':'S1固定结构、参数与初始状态；S2重新拟合后以干净历史更新状态，不能与DeepAR监督目标分离混称。','来源':'configs/rp1/tourism_ets_utility_v1.json'},
 {'模型或程序':'POD重建','参数选择依据':'固定秩100、100个观测位置；原始训练场建立POD基，采用列主元QR选点。','待补问题':'当前设置有登记和原始基线，不等于秩100或100个观测点最优。','来源':'configs/rp1/k3_reconstruction_v1.json'},
 {'模型或程序':'MHW识别','参数选择依据':'固定Hobday定义及作者程序：90%分位阈值、至少5日、合并不超过2日的间隔；气候参照1982—2011。','待补问题':'这些参数定义事件识别任务，本轮不作为水印调参变量。','来源':'configs/rp1/k4_mhw_domain_v1.json'}]
for x in model_basis:read(x['来源'])

discrepancies=[
 {'事项':'分类条件计数','当前结果':'256个修改型保护条件，184个通过条件，552项分类评分。','与旧资料的关系':'DSIT正文采用253个保护条件、181个通过条件；本表增加已有Farfoura修正版另外3条件和9项评分，未运行新实验。'},
 {'事项':'Farfoura版本','当前结果':'分类仅纳入逐记录修正版4条件；其他任务保留各自已登记适配。','与旧资料的关系':'旧分类Farfoura-PEE的12个条件、36项评分不并入；跨任务同名不代表同一实现。'},
 {'事项':'Tourism模型','当前结果':'ETS：20份保护载体、15份通过，两种用途共30项评分。','与旧资料的关系':'旧Tourism DeepAR结果保留为补充；S1/S2共享载体不重复计保护条件。'},
 {'事项':'Tourism零水印','当前结果':'保留PhiMark历史2个注册记录，单列注册范围说明。','与旧资料的关系':'旧S1注册范围与ETS完整历史不同；不能直接写为ETS新增注册已验证。'},
 {'事项':'旧入口计数','当前结果':'以逐条件来源及当前任务结果核对，不直接累加各版本总数。','与旧资料的关系':'k1_current_execution.json保留历史批次计数；本轮不改写执行入口。'}]

terms=[
 {'术语':'水印嵌入','本文用法':'修改载体数据以承载消息；零水印使用“注册”，不称为修改数据。'},
 {'术语':'水印提取','本文用法':'按算法原生恢复流程输出信息位；与真实消息的逐位比较称为BER评分。'},
 {'术语':'保护检查','本文用法':'无攻击BER、字段与失真预算，以及适用算法的嵌入完整性检查。'},
 {'术语':'用途评价','本文用法':'比较任务性能与输出变化；通过保护检查不代表用途合格。'},
 {'术语':'任务性能','本文用法':'对固定真值计算宏F1、准确率或RMSE；海洋热浪无独立事件真值时不使用准确率。'},
 {'术语':'输出变化','本文用法':'分类标签改变率、预测或重建输出变化RMSE、事件成员格点日改变率。'},
 {'术语':'模型输入用途S1','本文用法':'固定原模型；修改评价输入。ETS固定结构、参数和初始状态，仅递推状态。'},
 {'术语':'训练用途S2','本文用法':'用水印训练数据建立模型，按任务协议在干净评价数据上评分。'},
 {'术语':'领域计算用途S3','本文用法':'修改观测输入；领域程序及历史参照保持固定。'},
 {'术语':'条件数与评分数','本文用法':'一个分类保护条件对应3个分类器评分；条件数不是重复试验次数。'}]

tables={'任务结果总览':overview,'修改型保护条件':conditions,'修改型用途评分':utilities,'零水印注册':zero,
        '通用参数依据':common,'逐算法参数依据':param,'任务配置':task_params,'模型参数依据':model_basis,
        '版本与统计说明':discrepancies,'术语说明':terms,
        'HTRU2多攻击结果':sheets['HTRU2多攻击mBER'],'HTRU2攻击条件':sheets['HTRU2多攻击627项']}
for name,rows in tables.items():export(name,rows)
save('汇总数据.json',tables)

wb=Workbook();wb.remove(wb.active)
for name,rows in tables.items():
    ws=wb.create_sheet(name);hs=headers(rows);ws.append(hs)
    for x in rows:ws.append([x.get(k) for k in hs])
    ws.freeze_panes='E2' if name in ['修改型保护条件','修改型用途评分'] else 'B2';ws.auto_filter.ref=ws.dimensions
    for cell in ws[1]:cell.font=Font(name='微软雅黑',bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='24465C')
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font=Font(name='微软雅黑',size=11);cell.alignment=Alignment(vertical='top',wrap_text=True)
            if cell.row%2==0:cell.fill=PatternFill('solid',fgColor='F1F5F8')
            if isinstance(cell.value,float):cell.number_format='0.000000'
    for col in ws.columns:
        name_=col[0].value;ws.column_dimensions[col[0].column_letter].width=65 if any(w in name_ for w in ['依据','说明','来源','范围','设置','问题','关系']) else 23
    ws.sheet_view.zoomScale=85
wb.save(O/'总体结果与参数依据.xlsx')

esc=lambda s:html.escape(str(s))
def fmt(v):
    if v is None:return '—'
    if isinstance(v,float):return f'{v:.6g}'
    return str(v)
def cellhtml(v):
    if isinstance(v,str) and (R/v).exists() and v.startswith(('reports/','configs/','papers/')):
        return '<a href="'+esc(os.path.relpath(R/v,O))+'">'+esc(v)+'</a>'
    return esc(fmt(v))
def table(rows,columns=None):
    hs=columns or headers(rows)
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+esc(k)+'</th>' for k in hs)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+cellhtml(x.get(k))+'</td>' for k in hs)+'</tr>' for x in rows)+'</tbody></table></div>'

STYLE='''<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>
*{box-sizing:border-box}body{margin:0;background:#f5f7fa;color:#182534;font:16px/1.75 "Microsoft YaHei","Noto Sans CJK SC",sans-serif}main{max-width:1500px;margin:auto;padding:30px}h1,h2,h3{color:#000;line-height:1.4}h1{font-size:28px}h2{font-size:22px;margin-top:32px}p{max-width:1100px}nav{display:flex;gap:20px;flex-wrap:wrap}a{color:#165c87;text-decoration:none}a:hover{text-decoration:underline}.box{background:white;border:1px solid #dce3e9;border-radius:8px;padding:16px 22px;margin:20px 0}.scroll{overflow:auto;max-height:720px;border:1px solid #cbd5df;margin:12px 0;background:white}table{border-collapse:separate;border-spacing:0;width:100%;font-size:14px}th,td{border-bottom:1px solid #dce3e9;border-right:1px solid #e7ebef;padding:10px 12px;text-align:left;vertical-align:top;min-width:100px;max-width:650px;overflow-wrap:anywhere}th{position:sticky;top:0;background:#e9f0f5;z-index:2;color:#111}tr:nth-child(even) td{background:#fafcfd}td:first-child,th:first-child{position:sticky;left:0;z-index:1;background:#f0f4f7}th:first-child{z-index:3}.matrix td,.matrix th{min-width:115px;text-align:center}.matrix td:first-child{text-align:left;font-weight:600}.ok{color:#165a45}.bad{color:#963525}.partial{color:#8a5a12}.muted{color:#536273}summary{cursor:pointer;font-weight:600;padding:12px 0}small{font-size:12px}input{font:inherit;padding:8px 12px;width:min(100%,550px);border:1px solid #aab9c7;border-radius:4px}.tag{display:inline-block;background:#e8f0f6;padding:2px 8px;border-radius:4px} @media print{body{background:white}main{padding:0}.scroll{max-height:none;overflow:visible}nav,input{display:none}th,td{position:static!important;font-size:10px;min-width:0!important;padding:5px}h2{break-after:avoid}tr{break-inside:avoid}}
</style>'''
NAV='<nav><a href="总体结果.html">总体结果</a><a href="参数依据.html">参数依据</a><a href="总体结果与参数依据.xlsx">下载Excel</a><a href="verification.json">核验记录</a></nav>'
intro='<p>本报告整理当前主实验的保护检查、用途评分和参数设置，供后续汇报与参数研究使用。全部数值来自已保存结果，本轮未执行嵌入、提取、攻击、训练或预测。</p>'

matrix_cols=[('Dry Bean','S1'),('Dry Bean','S2'),('HTRU2','S1'),('HTRU2','S2'),('Electricity','S1'),('Electricity','S2'),('Tourism','S1'),('Tourism','S2'),('周海温','S1'),('日海温','S3')]
matrix='<div class="scroll matrix"><table><thead><tr><th>算法</th>'+''.join('<th>'+esc(ds)+'<br>'+st+'</th>' for ds,st in matrix_cols)+'</tr></thead><tbody>'
for m in methods:
    matrix+='<tr><td>'+esc(m)+'</td>'
    for ds,st in matrix_cols:
        ps=[p for p in conditions if (p['算法'],p['数据集'],p['用途阶段'],p['强度α'])==(m,ds,st,.01)]
        if not ps:
            text='本轮范围排除' if m in ['SCPW','GAHSW'] and ds not in ['Dry Bean','HTRU2'] else '未测';css='muted'
        else:
            n=sum(p['保护检查结果']=='通过' for p in ps)
            text=(f'{n}/{len(ps)}海区通过' if ds=='日海温' else '通过') if n==len(ps) else (f'{n}/{len(ps)}海区通过' if ds=='日海温' else ps[0]['保护检查结果'])
            css='ok' if n==len(ps) else 'partial' if n else 'bad'
        matrix+='<td class="'+css+'">'+text+'</td>'
    matrix+='</tr>'
matrix+='</tbody></table></div>'

body='<h1>数值型数据水印：总体实验结果</h1>'+NAV+intro
body+='<div class="box"><b>阅读顺序：</b>先看六套任务的结果规模，再看α=0.01下的算法覆盖；随后按任务查看性能与输出变化。修改型算法和零水印分别统计，历史版本不累加为当前结果。</div>'
body+='<h2>任务结果总览</h2>'+table(overview)+'<p>“保护检查通过”表示无攻击消息完整恢复、载体约束通过，且适用时原生嵌入完整；不表示攻击后仍可恢复，也不表示满足业务误差要求。以上为固定条件计数，不是重复试验的成功率。</p>'
body+='<h2>修改型算法覆盖：α=0.01</h2><p>S1：模型输入；S2：模型训练；S3：领域计算。日海温按4个海区分别检查。SCPW、GAHSW在预测和海温任务中的范围排除来自既有计算成本决策，不表示算法在理论上不可用。</p>'+matrix
body+='<h2>各任务的用途变化</h2><p>分类宏F1下降和RMSE相对变化：正值表示性能下降，负值表示本条件下改善。输出变化为0表示对应输出保持；海洋热浪报告事件成员变化，不称为识别准确率。下表默认展示α=0.01，全部强度见Excel。</p>'
for ds in ['Dry Bean','HTRU2','Electricity','Tourism','周海温','日海温']:
    uu=[u for u in utilities if u['数据集']==ds and u['强度α']==.01]
    body+='<details><summary>'+ds+'：'+str(len(uu))+'项用途评分</summary>'+table(uu,['算法','用途阶段','区域','模型或程序','性能指标','性能变化','输出指标','输出变化','结果来源'])+'</details>'
body+='<h2>HTRU2攻击鲁棒性</h2><p>修改型结果对应α=0.01；零水印不设α。每种方法固定33项攻击，mBER先按攻击类型内的强度求平均，再对4类等权平均。零水印的接收端信息需求不同，不能仅按此表作跨类型总体排名。</p>'+table(sheets['HTRU2多攻击mBER'])
body+='<h2>零水印注册结果</h2><p>3种零水印共21条历史注册记录，全部无攻击BER为0。数据未修改时引用对应的原始用途结果，不重复计入791项修改型用途评分。Tourism注册范围与当前ETS输入的关系单独注明。</p>'+table(zero)
body+='<h2>版本与统计说明</h2>'+table(discrepancies)
body+='<details><summary>术语与统计单位</summary>'+table(terms)+'</details>'
body+='<p><a href="修改型保护条件.csv">全部保护条件CSV</a> · <a href="修改型用途评分.csv">全部用途评分CSV</a> · <a href="source_manifest.json">来源文件及SHA256</a></p>'
(O/'总体结果.html').write_text('<!doctype html><html lang="zh-CN"><title>总体实验结果</title>'+STYLE+'<main>'+body+'</main></html>',encoding='utf-8')

body='<h1>数值型数据水印：参数设置与依据</h1>'+NAV
body+='<p>本表说明当前参数如何确定，以及哪些取值仍缺少验证。原文机制、误差上界推导、开发集选参和工程预设分别表述；已有实验采用某个值，不等于该值最优。</p>'
body+='<div class="box"><b>当前最需要补充的依据：</b>α档位的用途解释、载体覆盖与原生冗余的关系，以及搜索预算对嵌入完整性和计算开销的影响。格距推导已有记录，但只能说明如何满足改动预算，不能证明预算本身合理。本表不登记新实验，也不推荐未经验证的最优参数。</div>'
body+='<h2>共同实验设置</h2>'+table(common)
body+='<h2>26种算法的参数依据</h2><p>逐算法说明以登记配置和已有审查为依据，本轮未重新逐式核对全部论文。分类参数不能直接套用到时序或网格数据；具体任务实现版本见结果表。表内的进一步分析均为待办，不是已完成实验。</p><input id="search" placeholder="搜索算法、参数或待补问题" aria-label="搜索逐算法参数">'
body+='<section id="parameters">'+table(param)+'</section>'
body+='<h2>任务模型与程序参数</h2>'+table(model_basis)
body+='<details><summary>水印修改范围与评价参照</summary>'+table(task_params)+'</details>'
body+='<h2>术语说明</h2>'+table(terms)
body+='<p>文字已按humanizer-zh要求校对：保留原始数值、实现版本、条件与限定；使用水印嵌入、提取、载体、量化步长、原生恢复、任务性能和输出变化等明确术语。</p>'
body+='''<script>document.getElementById('search').addEventListener('input',e=>{const q=e.target.value.toLowerCase();document.querySelectorAll('#parameters tbody tr').forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(q))})</script>'''
(O/'参数依据.html').write_text('<!doctype html><html lang="zh-CN"><title>参数设置与依据</title>'+STYLE+'<main>'+body+'</main></html>',encoding='utf-8')
(O/'交付入口.html').write_text('<!doctype html><html lang="zh-CN"><title>总体结果与参数依据</title>'+STYLE+'<main><h1>总体结果与参数依据</h1>'+intro+NAV+'<p>结果表先展示总体情况，再提供分任务评分；参数表说明当前设置的来源及待补证据。原始结果、正式论文和实验入口均保持原样。</p></main></html>',encoding='utf-8')

assert all(hashlib.sha256((R/p).read_bytes()).hexdigest()==h for p,h in SOURCES.items())
assert Counter(z['数据集'] for z in zero)==Counter({'Dry Bean':6,'HTRU2':6,'Electricity':2,'Tourism':2,'周海温':1,'日海温':4})
assert all(z['无攻击BER']==0 and z['修改单元数']==0 for z in zero)
assert all(p['保护检查结果']!='待核对' for p in conditions)
save('source_manifest.json',{'sources':SOURCES,'count':len(SOURCES),'source_files_unchanged':True})
save('verification.json',{'status':'PASS','classification_conditions':256,'classification_admitted':184,'classification_scores':552,
    'protection_scenario_rows':len(conditions),'unique_modified_protection_conditions':528,'utility_scores':len(utilities),'zero_registrations':len(zero),
    'parameter_algorithms':len(param),'source_files_unchanged':len(SOURCES),'duplicate_conditions':0,'duplicate_scores':0,
    'new_embedding':0,'new_extraction':0,'new_attacks':0,'new_fits':0,'new_predictions':0,
    'scope':'核验当前汇总、条件关联和来源哈希；未重新执行实验，不代替所有历史算法的原文复现审查。',
    'language_review':'按humanizer-zh校对，保留数据及确定程度；参数取值不写为最优值。'})
print(json.dumps({'output':str(O),'overview':overview,'parameters':len(param),'sources':len(SOURCES)},ensure_ascii=False,indent=2))
