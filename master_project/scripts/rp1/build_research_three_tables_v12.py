"""Read saved evidence and publish three concise tables; never execute experiments."""
from pathlib import Path
from collections import defaultdict
from html import escape
import csv, hashlib, json, math, os
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from k1_utility_gate_v1 import utility_gate

ROOT=Path(__file__).resolve().parents[2]
SOURCES={}
def read_bytes(path):
    p=ROOT/path; b=p.read_bytes(); SOURCES[str(p.relative_to(ROOT))]=hashlib.sha256(b).hexdigest(); return b
def read(path): return json.loads(read_bytes(path))
def read_csv(path): return list(csv.DictReader(read_bytes(path).decode('utf-8-sig').splitlines()))
def write_json(p,d): p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
C=read('configs/rp1/research_three_tables_v12.json'); OUT=ROOT/C['output']; OUT.mkdir(exist_ok=True,parents=True)
read_bytes('scripts/rp1/build_research_three_tables_v12.py')
for source in {t['source'] for t in C['tasks']}:
    read_bytes(source)
for source in ['reports/system_maintenance/console_joint_v8/联合实验与选择过程对照报告.md',
               'reports/system_maintenance/console_selection_v7/可视化选择流程说明.md']:
    read_bytes(source)
CURRENT=read('configs/rp1/k1_current_execution.json')
K2_CURRENT=read('configs/rp1/k2_current_execution.json') if (ROOT/'configs/rp1/k2_current_execution.json').exists() else {}
K2_PATH=K2_CURRENT.get('quality','reports/rp1_k2_baselines_20261115/baseline_quality.json')
K2=read(K2_PATH) if (ROOT/K2_PATH).exists() else None
if K2:
    assert read(str(Path(K2_PATH).parent/'independent_verification.json'))['status']=='PASS'
K2_ROWS=K2['summary_rows'] if K2 else []
K2_REPORT=K2_CURRENT.get('report','reports/rp1_k2_baselines_20261115/电力负荷预测_原始基线与任务配置.html')
K2_NATIVE=bool(K2 and K2.get('implementation')=='author_R_source')
K2_NEXT='依据作者源码结果安排后续水印用途；原始误差单列' if K2_NATIVE else (('按已通过模型登记后续水印配置' if K2 and K2['eligible_models'] else '模型原始表现不足，暂不接入水印') if K2 else '完成配置与原始基线')
K2_DEEPAR=K2_CURRENT.get('selected_model')=='DeepAR'
K2_STATE=K2_CURRENT.get('display_status','原始基线已完成')
if K2_DEEPAR:
    K2_NEXT=K2_CURRENT['next_action']
    if K2_CURRENT['status']!='raw_baseline_completed':
        K2_ROWS=[{'方法':'DeepAR（当前用途模型）','客户平均RMSE':'尚未产生已核验分数','当前状态':K2_STATE},
                 {'方法':'周周期预测','客户平均RMSE':489.3316099709704,'当前状态':'复用已有参照'}]
K2U_CURRENT=read('configs/rp1/k2_watermark_current.json') if (ROOT/'configs/rp1/k2_watermark_current.json').exists() else {}
K2U=read(K2U_CURRENT['summary']) if K2U_CURRENT.get('status')=='verified' else None
K2U_ROWS=[]
K2U_SUMMARY=[]
if K2U:
    assert read(str(Path(K2U_CURRENT['summary']).parent/'independent_verification.json'))['status']=='PASS'
    display=read(K2U_CURRENT['display_summary'])
    K2U_ROWS=[dict(zip(display['headers'],row)) for row in display['rows']]
    for label in dict.fromkeys(r['label'] for r in K2U['conditions']):
        group=[r for r in K2U['conditions'] if r['label']==label]
        changes=[r['utility']['rmse_relative_increase_percent'] for r in group if r['utility'] is not None]
        K2U_SUMMARY.append({'水印算法':label,'保护条件':len(group),'BER为0':sum(r['recovery']['ber']==0 for r in group),'完成预测评分':len(changes),
                            'RMSE相对增加范围（%）':f'{min(changes):.4f} 至 {max(changes):.4f}' if changes else '未评价'})
K4_CURRENT=read('configs/rp1/k4_current_execution.json') if (ROOT/'configs/rp1/k4_current_execution.json').exists() else {}
K4=read(K4_CURRENT['summary']) if K4_CURRENT.get('status')=='verified' else None
K4_DISPLAY=read(K4_CURRENT['display_summary']) if K4 else None
if K4:
    assert read(str(Path(K4_CURRENT['summary']).parent/'independent_verification.json'))['status']=='PASS'
K3_CURRENT=read('configs/rp1/k3_current_execution.json') if (ROOT/'configs/rp1/k3_current_execution.json').exists() else {}
K3=read(K3_CURRENT['summary']) if K3_CURRENT.get('status')=='verified' else None
K3_DISPLAY=read(K3_CURRENT['display_summary']) if K3 else None
if K3: assert read(str(Path(K3_CURRENT['summary']).parent/'independent_verification.json'))['status']=='PASS'
read('configs/rp1/benchmark_registry_v1.json')
read('configs/rp1/four_task_dataset_algorithm_rules_v2.json')
read('configs/rp1/metric_test_rules_v4_1.json')
read('configs/rp1/task_metric_registry_v4_2.json')
NAMES={'dry_bean':'Dry Bean','htru2':'HTRU2'}
SCENE={'S1':'模型输入用途','S2':'训练用途'}
PROTECT=[]; SCORE=[]; ZERO=[]; RAW=[]

def add(r,label,path,zero=False):
    rec=r['recovery']; checks=r['input_checks']
    assert rec['ber']==rec['errors']/rec['information_bits']
    gate=utility_gate(r)['eligible']
    if r['method']=='SCPW-k1-v8': gate=gate and r['utility_gate']['eligible']
    if rec['errors']: state='不纳入用途：有误码'
    elif not gate: state='不纳入用途：原生嵌入未完成' if r['method']=='SCPW-k1-v8' else '不纳入用途：约束未通过'
    else: state='复用原始用途证据' if zero else '纳入用途比较'
    ds=NAMES[r['dataset']]; scene=SCENE[r['stage']]
    prefix={'用途场景':scene,'数据集':ds,'算法':label,'实现版本':r['method'],'强度':'无强度参数' if zero else r['alpha']}
    nrmse=checks.get('nrmse_all_fields_train_sd',checks.get('nrmse'))
    assert nrmse is not None
    row={**prefix,'错误位数':rec['errors'],'信息位数':rec['information_bits'],'无攻击BER':rec['ber'],
         'NRMSE':nrmse,'实际修改比例（%）':100*checks['modified_cells']/checks['total_cells'],
         '预算与字段':'通过' if checks['status']=='valid' else '不通过','用途处理':state,'来源':path}
    PROTECT.append(row);RAW.append((r,label,zero,gate,path))
    if zero:
        assert checks['modified_cells']==0 and gate
        ZERO.append({'算法':label,'用途场景':scene,'数据集':ds,'无攻击BER':rec['ber'],
                     '数值变化':'逐值不变','宏F1变化':'0（复用原始证据）','模型处理':'不新增训练或预测','来源':path})
    elif gate:
        assert len(r['watermark_results'])==3
        for s in r['watermark_results']:
            assert s['status']=='completed'
            d=100*(s['original_macro_f1']-s['metrics']['macro_f1'])
            assert math.isclose(d,s['macro_f1_drop_pp'],abs_tol=1e-10)
            SCORE.append({**prefix,'模型':s['family'],'原始宏F1':s['original_macro_f1'],
                          '水印宏F1':s['metrics']['macro_f1'],'宏F1下降（百分点）':d,
                          '原始准确率':s['original_accuracy'],'水印准确率':s['metrics']['accuracy'],
                          '准确率下降（百分点）':s['accuracy_drop_pp'],'来源':path})

for x in read_csv('reports/rp1_k1_remaining_20261115_v7/260项保护检查.csv'):
    add(read(x['来源']),x['算法'],x['来源'],x['算法'] in ['CuiXu2020','Zhao2024-RSD'])
for batch,label in [('rp1_k1_scpw_20261115_v8','SCPW'),('rp1_k1_phimark_20261115_v9','PhiMark')]:
    for r in read(f'reports/{batch}/run_summary.json')['conditions']:
        p=f'reports/{batch}/{r["condition"]}/result.json'
        saved=read(p); assert saved==r
        add(saved,label,p,label=='PhiMark')
assert len(PROTECT)==CURRENT['current_protection_conditions']==276
assert len(SCORE)==CURRENT['formal_utility_score_records']==576
assert len(ZERO)==CURRENT['zero_registration_conditions']==12
assert len({r['算法'] for r in PROTECT})==CURRENT['evaluated_algorithms']==25
assert sum(g and not z for _,_,z,g,_ in RAW)==192
assert sum(r['recovery']['errors']>0 for r,_,z,_,_ in RAW if not z)==64
assert sum(not g for _,_,z,g,_ in RAW if not z)==72

def rng(values): return f'{min(values):.4f} 至 {max(values):.4f}' if values else '未评价'
def kv(headers,rows): return [dict(zip(headers,row)) for row in rows]
METRIC=kv(['研究归属／评价方面','指标','要回答的问题','怎样得到结果','怎样读结果'],C['metrics'])
SUPPLEMENT=kv(['研究归属','补充记录','怎样得到结果','说明'],C['supplemental'])
OLD_METRICS=read_csv('reports/rp1_metric_framework_20261112_v4/评价指标体系表.csv')
OLD_SUPPLEMENT=read_csv('reports/rp1_metric_framework_20261112_v4/补充指标.csv')
TECH=[]
ids={row[1].split()[0] for row in C['metrics']}
for r in OLD_METRICS+OLD_SUPPLEMENT:
    if r['编号'] in ids:
        TECH.append({'编号':r['编号'],'指标':r['评价指标'],'计算规则':r['计算方式'],'单位':r['单位与方向']})
ARCHIVE=[{'编号':r['编号'],'指标':r['评价指标'],'保留位置':'历史补充诊断；当前任务未采用'} for r in OLD_METRICS+OLD_SUPPLEMENT if r['编号'] in ['U09','U10','U12a','U12b','U13a','U13b']]
TASK=[];TASK_DETAIL=[]
for t in C['tasks']:
    TASK.append({'用途场景':t['scene'],'任务类别':t['task_type'],'任务／数据集':t['task']+'\n'+t['dataset']+'\n'+t['io'],
                 '数据结构／新增覆盖':t['structure']+'\n'+t['coverage'],
                 '水印改在哪里':t['watermark'],'当前状态／下一步':t['status']+'\n'+t['next']})
    TASK_DETAIL.append({'编号':t['id'],'用途场景':t['scene'],'任务类别':t['task_type'],'任务':t['task'],'数据集':t['dataset'],
                        '数值特征':t['features'],'输入与输出':t['io'],'模型或程序':t['model'],
                        '评价参照':t['reference'],'对应指标':t['metrics'],'旧协议编号':t['legacy'],'来源':t['source']})
BASE=[]
for d in NAMES:
    p=f'reports/rp1_k1_baselines_20261114/{d}/raw_quality.json'
    for r in read(p)['results']:
        BASE.append({'数据集':NAMES[d],'模型':r['family'],'原始宏F1':r['metrics']['macro_f1'],
                     '原始准确率':r['metrics']['accuracy'],'来源':p})
BYUSE=[]
for stage in SCENE.values():
    for ds in NAMES.values():
        rows=[x for x in PROTECT if x['用途场景']==stage and x['数据集']==ds and x['强度']!='无强度参数']
        scores=[x for x in SCORE if x['用途场景']==stage and x['数据集']==ds]
        passed=sum(x['用途处理']=='纳入用途比较' for x in rows)
        BYUSE.append({'用途场景':stage,'任务／数据集':('豆类品种识别' if ds=='Dry Bean' else '脉冲星候选识别')+'\n'+ds,
                      '修改型条件：纳入／已测':f'{passed} / {len(rows)}',
                      '正式分类评分':len(scores),'宏F1下降范围（百分点）':rng([x['宏F1下降（百分点）'] for x in scores])})
ALG=[]
for label in dict.fromkeys(r['算法'] for r in PROTECT):
    rows=[r for r in PROTECT if r['算法']==label]
    scores=[r['宏F1下降（百分点）'] for r in SCORE if r['算法']==label]
    z=rows[0]['强度']=='无强度参数'
    ALG.append({'算法':label,'类型':'零水印' if z else '修改型水印','检查条件':len(rows),
                '无攻击有误码':sum(r['错误位数']>0 for r in rows),
                '进入用途比较／复用':sum(r['用途处理'] in ['纳入用途比较','复用原始用途证据'] for r in rows),
                '用途结果':'数据不变，复用原始证据' if z else '宏F1下降 '+rng(scores)+' 个百分点' if scores else '无合格条件，不评价用途'})
BYALGO=[]
for a in ALG:
    if a['类型']=='零水印':continue
    for scene in SCENE.values():
        for ds in NAMES.values():
            ss=[s for s in SCORE if s['算法']==a['算法'] and s['用途场景']==scene and s['数据集']==ds]
            BYALGO.append({'算法':a['算法'],'用途场景':scene,'数据集':ds,'评分数':len(ss),'宏F1下降范围（百分点）':rng([s['宏F1下降（百分点）'] for s in ss])})
PENDING=read('reports/rp1_k1_scpw_20261115_v8/remaining_disposition.json')['items']
PENDING= [{'算法':r['method'],'当前状态':r['state'],'原因':r['reason']} for r in PENDING]
OVERVIEW=kv(['研究部分','已有结果','主要缺项'],[
 ['研究内容一：数据保护评价','25种算法，276个无攻击检查条件；已记录失真与字段检查。','新一轮攻击、容量、保留比例未开展；其他数据结构待补。'],
 ['研究内容二：数据用途评价','两个表格分类任务，覆盖模型输入与训练用途；576项正式评分。','预测、场重建、程序输入用途的新协议实验待开展；均值、方差待统一汇总。'],
 ['研究内容三：系统设计与实现','已有登记、处理、筛选和展示；Wine、Energy、Bike已有系统案例。','系统结果单独保留；当前算法与任务尚未全部接入。']])
PROTECTION_SUMMARY=kv(['对象','无攻击检查结果','用途处理'],[
 ['修改型水印：22种／264个条件','200个BER=0；64个BER>0；264个均通过预算与字段检查。','192个纳入用途；64个误码及8个嵌入未完成条件不纳入。'],
 ['零水印：3种／12个注册条件','12个BER=0；数值、标签与顺序保持不变。','复用原始用途证据；不新增分类训练或预测。']])
assert all(r['预算与字段']=='通过' for r in PROTECT)
PLANNED=kv(['用途场景','任务','当前状态','下一步'],[
 ['模型输入用途／训练用途','电力负荷预测','已有任务协议，尚无本协议的水印结果','完成配置与原始基线'],
 ['模型输入用途','稀疏海温场重建','已有任务协议，尚无本协议的水印结果','落实数据、观测点与原始重建'],
 ['程序输入用途','海洋热浪识别','已有任务协议与历史材料，连续期规则待核验','保存原始事件及成员日']])
if K2:
    OVERVIEW[1]['已有结果']+=(' 电力负荷：'+K2_STATE+'；后续固定采用DeepAR。' if K2_DEEPAR else ' 电力负荷原始基线已完成：两个模型、三个简单参照。')
    OVERVIEW[1]['主要缺项']='预测水印实验未开展；场重建、程序输入用途待落实。数据性质结果待统一汇总。'
    PLANNED[0]['当前状态']=(K2_STATE+'；尚无水印结果' if K2_DEEPAR else ('作者源码原始基线完成；' if K2_NATIVE else '原始基线完成；')+str(len(K2['eligible_models']))+'个模型优于最佳简单参照；尚无水印结果')
    PLANNED[0]['下一步']=K2_NEXT
if K2U:
    OVERVIEW[0]['已有结果']+=f" 电力预测另完成{K2U['protection_completed']}个无攻击保护检查条件。"
    OVERVIEW[1]['已有结果']+=f" DeepAR模型输入用途完成{K2U['utility_completed']}项预测评分。"
    OVERVIEW[1]['主要缺项']='预测的训练用途尚未开展；场重建、程序输入用途待落实。'
    PLANNED[0]['当前状态']=f"模型输入用途完成{K2U['utility_completed']}项评分；训练用途尚未开展"
    PLANNED[0]['下一步']='整理模型输入用途结果，完成训练输入与原始监督目标分离适配'
if K4:
    OVERVIEW[0]['已有结果']+=f" 海洋热浪另完成{K4['protection_completed']}个无攻击保护检查条件。"
    OVERVIEW[1]['已有结果']+=f" 领域计算用途完成{K4['utility_completed']}项事件归属评分。"
    OVERVIEW[1]['主要缺项']='预测的训练用途和海温场重建尚未开展；数据性质结果待统一汇总。'
    PLANNED[2]['用途场景']='领域计算用途'
    PLANNED[2]['当前状态']=f"原始事件已核验，完成{K4['utility_completed']}项水印用途评分"
    PLANNED[2]['下一步']='整理区域与强度差异；固定气候参照和程序'
if K3:
    OVERVIEW[0]['已有结果']+=f" 海温场另完成{K3['protection_completed']}个无攻击保护条件。"
    OVERVIEW[0]['主要缺项']='新一轮攻击、容量和保留比例未开展；失真结果待跨任务统一汇总。'
    OVERVIEW[1]['已有结果']+=f" 海温场模型输入用途完成{K3['utility_completed']}项重建评分。"
    OVERVIEW[1]['主要缺项']='预测训练用途尚未开展；数据性质结果待统一汇总。'
    PLANNED[1]['当前状态']=f"原始基线完成；{K3['utility_completed']}项重建用途评分"
    PLANNED[1]['下一步']='整理相同强度下的重建误差与输出变化'
ROBUST=read(C['robustness_review'])
ROBUST_ROOT=str(Path(C['robustness_review']).parent)
assert read(ROBUST_ROOT+'/verification.json')['status']=='PASS'
ROBUST_REPORT=ROBUST_ROOT+'/HTRU2_鲁棒性最终汇总.html'
ROBUST_LEAD='HTRU2固定配置鲁棒性比较完成：19种方法、361项攻击和19项无攻击基线。Farfoura新配置完成19项攻击；QIM、NSHGW删除定位已修正。高覆盖配置和特征退化案例单列解释。'
OVERVIEW[0]['已有结果']+=' HTRU2另有361项攻击评分，已完成结果审查。'
OVERVIEW[0]['主要缺项']='容量和连续截取待开展；失真结果待跨任务汇总。HTRU2当前固定配置鲁棒性比较已完成。'

FAR=read(C['farfoura_utility'])
FAR_ROOT=str(Path(C['farfoura_utility']).parent)
assert read(FAR_ROOT+'/verification.json')['status']=='PASS'
FAR_SOURCE=read(FAR_ROOT+'/summary.json')
assert FAR_SOURCE['new_utility_scores']==3 and FAR_SOURCE['new_training']==0
OVERVIEW[1]['已有结果']+=' Farfoura逐记录v2补齐3项模型输入用途评分，预测均不变；分类证据共579项，历史576项与本版本3项分列。'
ROBUST_LEAD+=' Farfoura同一配置的3项用途评分已补齐，三个模型预测均不变。'
for finding in ROBUST['findings']:
    if finding['问题']=='Farfoura载体选择已修正':
        finding['后续处理']='同一配置已补齐3项用途评分；三模型预测均不变。旧用途分数保留原版本。'


ZERO_AUDIT=read(C['zero_ber_audit'])
assert read(str(Path(C['zero_ber_audit']).parent/'verification.json'))['status']=='PASS'
ROBUST_LEAD='HTRU2本轮鲁棒性实验已结束：19种方法、361项攻击和19项无攻击基线。最终图表、Excel和结论统一；CuiXu2020单列特征退化案例。Farfoura同一配置的3项用途评分已补齐。'
OVERVIEW[0]['已有结果']+=' 全零BER机制复查已完成，核查证据保留在原审查报告。'


CAP=read(C['capacity'])
assert read(str(Path(C['capacity']).parent/'verification.json'))['status']=='PASS'
assert CAP['counts']['conditions']==99 and CAP['counts']['new_conditions']==77 and CAP['counts']['reused_conditions']==22
CAP_ROWS=[{k:r[k] for k in ['算法','测试方式','容量结论']} for r in CAP['summary']]
OVERVIEW[0]['已有结果']+=' HTRU2容量完成99个长度条件（77新增、22复用），69个合格；11种变长测试、11种当前固定接口。'
OVERVIEW[0]['主要缺项']='连续截取未开展；失真结果待跨任务汇总。容量已完成HTRU2当前长度网格，固定接口与测试上限单列。'

ZERO_SUM=[]
for name in ['CuiXu2020','Zhao2024-RSD','PhiMark']:
    aux={'CuiXu2020':'保存特征掩码','Zhao2024-RSD':'保存数值字符证书，含接近原始数值序列的信息','PhiMark':'保存分区参数与登记码；固定公开源码适配'}[name]
    ZERO_SUM.append({'算法':name,'注册条件':4,'无攻击BER':'全部为0','用途结果':'数值不变；宏F1与准确率变化为0','辅助信息／实现依据':aux})

CSS='''@font-face{font-family:Local;src:url('../rp1_metric_framework_20261112_v4/ui_font.ttf')}*{box-sizing:border-box}body{margin:0;background:#f3f5f7;color:#202b36;font:16px/1.65 Local,"Microsoft YaHei",sans-serif}main{max-width:1320px;margin:auto;padding:26px 28px 56px}header,section,details{background:#fff;border:1px solid #dde3e9;border-radius:10px;padding:22px;margin:0 0 20px}h1{font-size:28px;color:#111;margin:0 0 12px}h2{font-size:21px;color:#111;margin:0 0 14px}p{margin:10px 0}.lead{font-size:18px}.muted{font-size:14px;color:#53606b}nav{display:flex;gap:16px;flex-wrap:wrap;margin:12px 0}a{color:#175e91;text-decoration:none}a:hover{text-decoration:underline}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;table-layout:fixed;font-size:15px}th,td{padding:12px 13px;border:1px solid #dce2e8;text-align:left;vertical-align:top;overflow-wrap:anywhere;white-space:pre-line}th{background:#eaf0f5;font-weight:600}tbody tr:nth-child(even){background:#fafbfd}.wide{table-layout:auto;min-width:1000px}.wide td{min-width:95px}.wide td:last-child{max-width:260px}summary{font-size:17px;font-weight:bold;cursor:pointer}details>div,details>p{margin-top:16px}.note{padding:12px 16px;background:#eef5f9;border-left:4px solid #3b7398}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:18px}.card{padding:18px;border:1px solid #dce2e8;border-radius:8px}.card strong{font-size:21px;display:block}.pill{display:inline-block;padding:2px 8px;border-radius:4px;background:#eaf0f5;font-size:13px}@media(max-width:760px){main{padding:12px}header,section,details{padding:16px}.cards{grid-template-columns:1fr}table{min-width:850px}h1{font-size:24px}}@media print{body{background:white}main{padding:0;max-width:none}nav,.download{display:none}header,section,details{border-radius:0;break-inside:avoid}table{font-size:10px}td,th{padding:5px}details:not([open]){display:none}}'''
TITLES=['评价指标体系表','实验结果汇总表','数据集与任务表']
def link(path,label=None):
    target=os.path.relpath(ROOT/path,OUT);return '<a href="'+escape(target,quote=True)+'">'+escape(label or Path(path).name)+'</a>'
def table(rows,wide=False):
    assert rows and all(list(r)==list(rows[0]) for r in rows)
    for r in rows: assert all(v is not None and str(v).strip() for v in r.values()),r
    head=''.join('<th scope="col">'+escape(k)+'</th>' for k in rows[0])
    body=''
    for row in rows:
        body+='<tr>'
        for k,v in row.items():
            if k=='来源':cell=link(str(v),'原始记录')
            elif isinstance(v,float):cell=escape(f'{v:.8g}')
            else:cell=escape(str(v))
            body+='<td>'+cell+'</td>'
        body+='</tr>'
    widths='<colgroup>'+''.join(f'<col style="width:{w}%">' for w in [12,25,18,23,22])+'</colgroup>' if list(rows[0])==['任务类别','任务／数据集','数据结构／新增覆盖','水印改在哪里','当前状态／下一步'] else ''
    return '<div class="scroll"><table'+(' class="wide"' if wide else '')+'>'+widths+'<thead><tr>'+head+'</tr></thead><tbody>'+body+'</tbody></table></div>'
def section(title,body):return '<section><h2>'+escape(title)+'</h2>'+body+'</section>'
def detail(title,body):return '<details><summary>'+escape(title)+'</summary>'+body+'</details>'
def p(t):return '<p>'+escape(t)+'</p>'
def page(title,lead,body):
    nav='<nav><a href="交付入口.html">总览</a>'+''.join('<a href="'+x+'.html">'+x+'</a>' for x in TITLES)+'</nav>'
    download=('<p class="download"><a href="'+title+'.xlsx">下载本表 Excel</a> · <a href="三张表_统一工作簿.xlsx">下载三表工作簿</a></p>') if title in TITLES else '<p class="download"><a href="三张表_统一工作簿.xlsx">下载三表工作簿</a></p>'
    html='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title><style>'+CSS+'</style></head><body><main><header>'+nav+'<h1>'+title+'</h1><p class="lead">'+escape(lead)+'</p><p class="muted">v12 · 当前任务与已保存结果 · 生成表格不触发实验</p>'+download+'</header>'+body+'</main></body></html>'
    (OUT/(title+'.html')).write_text(html,encoding='utf-8')

body=''
for group,indices in [('研究内容一：数据保护评价',range(0,4)),('保护与用途共用：数据失真和修改范围',range(4,7)),('研究内容二：数据性质保持',range(7,9)),('研究内容二：下游用途保持',range(9,15))]:
    body+=section(group,table([METRIC[i] for i in indices]))
body+=section('补充指标与对照记录',table(SUPPLEMENT))
body+=section('统一读法',p('BER=0表示读出的每一位都与原水印相同。擦除位计入误码，分母保持原始信息位数；提取程序不读取真实消息。仅能判断“有没有水印”的方法不纳入本benchmark。')+p('分类宏F1对各类别等权，适用于当前二分类和多分类；准确率作为对照。宏F1从0.90降至0.89，下降1个百分点。RMSE表示结果与参照之间的典型误差大小。')+p('任务性能与真实标签或完整场比较；输出保持与原始数据产生的输出比较。两者可以同时使用，不重复计算输入失真。')+p('常量字段不参与NRMSE、归一化均值和方差的分母，单独检查是否改变；参考标准差和方差固定，均使用ddof=0。原始RMSE为0时报告绝对增量；角度输出使用环形差。')+p('研究内容三承接登记、处理、评价、筛选和追溯；系统实现与案例证据在实验结果汇总表中单列。'))
body+=detail('计算公式与既有规则',table(TECH,True)+p('容量和保留比例只报告已测试范围。现有截取规则登记64位消息；其他原生长度的测试条件须在开展前登记。有效消息容量和连续截取尚未开展；HTRU2已完成随机删除，保留比例按该删除规则单列。')+link('configs/rp1/metric_test_rules_v4_1.json','研究内容一测试规则')+' · '+link('configs/rp1/task_metric_registry_v4_2.json','任务与指标登记'))
body+=detail('保留的历史诊断项',p('以下项目不进入当前任务的主表；原定义与历史结果继续保留。')+table(ARCHIVE))
page(TITLES[0],'保护评价看水印能否恢复；用途评价看数据交给模型或程序后，结果改变多少。',body)

body=section('先按水印进入流程的位置分组',table(C['scenarios'])+p('模型包括从数据中建立的分类器、预测模型和重建基底；领域计算用途采用固定规则，不训练模型。表格、时间序列、网格作为独立的数据结构字段。'))
for scene in [s['用途场景'] for s in C['scenarios']]:
    rows=[{k:v for k,v in t.items() if k!='用途场景'} for t in TASK if t['用途场景']==scene]
    body+=section(scene,table(rows))
phase_note=('电力负荷原始基线已完成。下一步：'+K2_NEXT+'。海洋热浪识别继续补齐领域计算用途，海温场重建补充空间结构。') if K2 else '先落实电力负荷预测的配置与原始基线，同时补充模型输入和训练用途；随后落实海洋热浪识别，补齐领域计算用途。海温场重建补充空间结构。'
if K4:phase_note='分类模型输入与训练用途、电力预测模型输入用途、海洋热浪领域计算用途已有结果；下一批补海温场重建和预测训练用途。'
if K2_DEEPAR: phase_note='电力负荷预测采用论文平均RMSE最优的DeepAR。'+K2_STATE+'；下一步：'+K2_NEXT+'。合并回归与CatBoost保留历史结果，不再新增运行。'
if K2U: phase_note=f"电力负荷预测已完成首批模型输入用途：{K2U['protection_completed']}个保护条件、{K2U['utility_completed']}项预测评分。接下来准备训练用途；海洋热浪识别和海温场重建仍待落实。"
if K4: phase_note='分类模型输入与训练用途、电力预测模型输入用途、海洋热浪领域计算用途已有结果；海温场重建待完成。'
if K3: phase_note='分类、预测、海温场重建的模型输入用途，以及分类训练用途和海洋热浪领域计算用途均已有结果；下一步汇总用途差异与数据性质，预测训练用途单独安排。'
body+=section('本阶段的安排',p(phase_note)+p('模型训练只使用登记的训练输入；真实标签、未来目标或完整评价场由评分流程保管。原始任务有效后，再匹配适用水印算法并开展保护与用途评价。')+p('Dry Bean和HTRU2的标签、ID保持不变，仅修改登记的数值字段。零水印不改数值，因此复用原始模型与用途证据。'))
if K2: body+=detail('电力负荷预测：原始基线',table(K2_ROWS)+link(K2_REPORT,'完整结果与可执行配置'))
if K4: body+=detail('海洋热浪识别：原始事件与用途结果',table(K4_DISPLAY['baseline'])+p(K4_DISPLAY['lead'])+link(K4_CURRENT['report'],'原始程序、固定规则与96条件结果'))
if K3: body+=detail('海温场重建：原始基线与用途结果',table(K3_DISPLAY['baseline'])+p(K3_DISPLAY['lead'])+link(K3_CURRENT['report'],'24条件结果与作者流程'))
body+=detail('输入、输出、模型与指标对应',table(TASK_DETAIL,True))
body+=detail('具体协议与原始基线',p('现有K1—K4只作为协议引用编号，不作为用途分类。模型参数和划分仍引用冻结配置。')+table(BASE)+p('气体传感器数据已完成原始基线，但部分模型几乎漏识别类别6，暂停主用途评价；不列入当前任务主表。')+link('reports/rp1_k1_baselines_20261114/K1_三套分类任务配置与原始结果.html','原始分类基线报告')+' · '+link('reports/rp1_task_protocol_audit_20261114_v2/四项任务协议对齐与简化审查.html','任务协议来源'))
page(TITLES[2],'从用途选择任务和数据集。每行说明实际要做什么、水印改在哪里，以及目前做到哪一步。',body)

body=section('整体进展',table(OVERVIEW))
body+=section('研究内容一：HTRU2鲁棒性最终结果',p(ROBUST_LEAD)+table(ROBUST['summary'])+link(ROBUST_REPORT,'最终图表与逐条件结果'))
body+=detail('已有机制核查记录',p('10种方法、190份攻击结果已复查。详细机制与载体证据保留在原报告。')+link(ZERO_AUDIT['report'],'逐算法复查与载体证据'))
body+=detail('鲁棒性：已解决与保留的问题',table(ROBUST['findings']))
body+=section('研究内容一：HTRU2有效消息容量',p(CAP['lead'])+table(CAP_ROWS)+p(CAP['rule'])+link(CAP['report'],'容量明细、BER图与冻结规则'))
body+=section('Farfoura逐记录v2：同一配置的保护与用途',p(FAR['conclusion'])+table(FAR['rows'])+p('本版本新增3项用途评分，与既有同版本保护结果关联；下方历史576项评分仍按原版本保存。分类证据合计579项，不跨版本拼接保护和用途结论。')+link(FAR['report'],'保护、用途和转换对照完整结果'))
body+=section('研究内容一：分类任务的无攻击保护检查',table(PROTECTION_SUMMARY)+p('一个条件由数据集、算法配置、强度及用途场景确定。25种算法已开展评估，保留清单共36种；该比例不是整体研究完成度。失真范围与逐条件结果在下方展开项。'))
body+=section('研究内容二：历史批次分类用途（576项）',table(BYUSE)+p('每个纳入条件分别由逻辑回归、HGB、RBF-SVM评分。范围取已纳入条件与三个模型的最小值、最大值，不是平均值或算法排名。正值表示下降，负值表示该固定评价集上提高。')+p('576项评分来自192个修改型条件。64个误码条件及8个SCPW嵌入未完成条件不进入用途汇总；历史误码条件的21项评分仅归档。'))
if K2:
    k2_title='电力负荷预测：'+(K2_STATE if K2_DEEPAR else '原始基线已完成')
    k2_note=('固定采用DeepAR，原始模型只训练一次；合并回归和CatBoost不再新增运行。' if K2_DEEPAR else '两个原始模型各拟合一次。')+'全部321条序列、最后168小时，主分数为逐客户RMSE的等权平均。周周期预测只作原始表现参照。'+('水印用途结果另列下表。' if K2U else '水印实验尚未开展。')+'这些原始分数不计入576项水印分类评分。'
    body+=section(k2_title,table(K2_ROWS)+p(k2_note)+link(K2_REPORT,'查看完整基线与任务配置'))
if K2U:
    body+=section('电力负荷预测：已完成的模型输入用途',table(K2U_SUMMARY)+p('固定DeepAR模型，8种水印各3档强度；仅无攻击BER为0且载体约束通过的条件进入用途评分。正值表示误差增加，负值表示该固定评价周误差减小。表内范围用于定位结果，不是总体排名。')+p('采用一次固定预测随机数的干净输入对照；转换影响单列。新增模型训练0次。上方276个保护条件和576项分类评分仍指分类任务，预测条件单独统计。')+link(K2U_CURRENT['report'],'逐条件结果与可执行配置'))
if K4:
    body+=section('海洋热浪识别：已完成的领域计算用途',p(K4_DISPLAY['lead'])+table(K4_DISPLAY['summary'])+p(K4_DISPLAY['conclusion'])+p('固定作者Python程序，1982—2011年气候参照保持原始；只修改2012—2021年海温，评分2013—2020年事件归属。无模型训练。转换对照与误码条件单列。')+link(K4_CURRENT['report'],'逐区域结果、原始事件与完整规则'))
if K3: body+=section('海温场重建：已完成的模型输入用途',p(K3_DISPLAY['lead'])+table(K3_DISPLAY['summary'])+p(K3_DISPLAY['conclusion'])+link(K3_CURRENT['report'],'原始基线、24条件与转换对照'))
body+=section('零水印：数据不变，复用用途证据',table(ZERO_SUM)+p('三种方案各有两个数据集、两种用途的4个注册条件，共12个。它们不修改数值，宏F1和准确率变化为0；这些证据不加入修改型的576项评分。PhiMark按固定公开源码适配，论文全文尚未核对。'))
body+=section('后续用途安排',table(PLANNED))
body+=section('研究内容三：系统已有成果',p('已有数据登记、候选筛选、水印处理、核验和结果展示。Wine、Energy、Bike已有案例；系统分支包含攻击与用途联合评价，按自己的实现和条件保存。')+p('系统案例未计入上方276个保护条件和576项分类评分。最新分类算法与任务尚未全部接入系统。')+link('reports/system_maintenance/console_joint_v8/联合实验与选择过程对照报告.md','系统联合实验与选择过程对照')+' · '+link('reports/system_maintenance/console_selection_v7/可视化选择流程说明.md','系统可视化流程'))
body+=detail('25种算法的已测结果',table(ALG)+p('表内范围跨数据集、用途与模型，只用于定位结果。比较具体算法时查看下一项中的相同数据集与用途条件。'))
body+=detail('分算法、数据集与用途的结果',table(BYALGO))
body+=detail('276个保护检查条件',table(PROTECT,True))
body+=detail('576项正式分类评分',table(SCORE,True))
body+=detail('原始分类基线与零水印记录',table(BASE)+table(ZERO,True))
body+=detail('11种尚未开展评估的算法',table(PENDING)+p('保留清单不等于全部适用于当前任务。真实波形、地形或领域关系要求，应由相应用途决定是否纳入；GADEW按用户要求暂缓。'))
body+=detail('历史成果与数据来源',p('历史研究包含其他数据集、攻击与用途结果。它们沿用原协议，复用时逐项核对，不直接并入本表统计。')+link('reports/rp1_teacher_delivery_20261112_v3/交付入口.html','此前组会材料')+' · '+link('reports/rp1_k1_remaining_20261115_v7/DryBean_HTRU2_剩余算法整批评估结果.html','前23种算法')+' · '+link('reports/rp1_k1_scpw_20261115_v8/DryBean_HTRU2_SCPW实验结果.html','SCPW批次')+' · '+link('reports/rp1_k1_phimark_20261115_v9/DryBean_HTRU2_PhiMark实验结果.html','PhiMark批次')+' · <a href="source_manifest.json">本表来源与哈希</a>')
page(TITLES[1],(('海温场重建新增'+str(K3['utility_completed'])+'项用途评分。' if K3 else '')+'分类共579项（历史576项＋Farfoura新版本3项）、电力预测22项、海洋热浪'+str(K4['utility_completed'])+'项用途评分。不同任务按各自指标展示。' if K4 else ('分类用途已有576项正式评分；电力预测新增'+str(K2U['utility_completed'])+'项模型输入用途评分。两类任务按各自指标展示。' if K2U else '当前新协议结果集中在两套表格分类任务：25种算法已评估，192个修改型条件产生576项正式分类评分。')),body)

cards='<div class="cards">'+''.join('<div class="card"><strong><a href="'+n+'.html">'+n+'</a></strong><p>'+txt+'</p></div>' for n,txt in zip(TITLES,['评什么、怎样得到结果。','哪些已完成，实际结果怎样。','数据拿来做什么，水印改在哪里。']))+'</div>'
body=section('三张表',cards)+section('研究结构',table(OVERVIEW))+section('实验如何组织',p(C['workflow'])+table(C['scenarios']))+section('当前决定',p(phase_note+' '+ROBUST_LEAD+' '+CAP['lead'])+p('表格只汇总已保存结果；生成页面不会嵌入、提取、训练或预测。'))
page('交付入口',C['purpose'],body)

SHEETS={
 TITLES[0]:[('主指标',METRIC),('补充指标与对照',SUPPLEMENT),('计算规则',TECH),('历史诊断项',ARCHIVE)],
 TITLES[2]:[('任务安排',TASK),('场景说明',C['scenarios']),('任务配置索引',TASK_DETAIL),('原始基线',BASE)],
 TITLES[1]:[('整体进展',OVERVIEW),('保护结果',PROTECTION_SUMMARY),('分类用途结果',BYUSE),('零水印结果',ZERO_SUM),('待开展用途',PLANNED),('25种算法',ALG),('分算法与用途',BYALGO),('276个保护条件',PROTECT),('576项分类评分',SCORE),('零水印注册',ZERO),('原始基线',BASE),('尚未评估算法',PENDING)]}
# Detailed audit stays in its frozen source report; final tables show unannotated scores.
SHEETS[TITLES[1]].insert(2,('Farfoura新版本用途',FAR['rows']))
SHEETS[TITLES[1]].insert(2,('Farfoura转换对照',FAR['conversion_rows']))
SHEETS[TITLES[1]].insert(3,('Farfoura保护用途结论',FAR['conclusion_rows']))
SHEETS[TITLES[1]].insert(1,('HTRU2容量结论',CAP['summary']))
SHEETS[TITLES[1]].append(('HTRU2容量99条件',CAP['details']))
SHEETS[TITLES[1]].insert(4,('HTRU2鲁棒性结论',ROBUST['summary']))
SHEETS[TITLES[1]].insert(2,('HTRU2审查问题',ROBUST['findings']))
SHEETS[TITLES[1]].insert(3,('HTRU2删除BER',ROBUST['deletion']))
if K2:
    SHEETS[TITLES[1]].insert(3,('电力负荷原始基线',K2_ROWS))
    SHEETS[TITLES[2]].append(('电力负荷原始基线',K2_ROWS))
if K2U:
    SHEETS[TITLES[1]].insert(4,('电力预测水印用途',K2U_SUMMARY))
    SHEETS[TITLES[1]].append(('电力预测24条件',K2U_ROWS))

if K4:
    SHEETS[TITLES[1]].insert(5,('海洋热浪水印用途',K4_DISPLAY['summary']))
    SHEETS[TITLES[1]].append(('海洋热浪96条件',K4_DISPLAY['details']))
    SHEETS[TITLES[2]].append(('海洋热浪原始结果',K4_DISPLAY['baseline']))

if K3:
    SHEETS[TITLES[1]].insert(6,('海温场水印用途',K3_DISPLAY['summary']))
    SHEETS[TITLES[1]].append(('海温场24条件',K3_DISPLAY['details']))
    SHEETS[TITLES[2]].append(('海温场原始基线',K3_DISPLAY['baseline']))

def workbook(path,groups):
    wb=Workbook();wb.remove(wb.active)
    guide=wb.create_sheet('阅读说明')
    guide.append(['研究表','先看什么','说明'])
    for item,target in [
        (['评价指标体系表','主指标、补充指标与对照','保护评价看水印能否恢复；用途评价看数据使用结果的变化。'],'主指标'),
        (['实验结果汇总表','整体进展、保护结果、分类用途结果','修改型与零水印分开；不纳入用途的条件保留原因。'],'整体进展'),
        (['数据集与任务表','任务安排、场景说明','按模型输入、训练、程序输入三种场景组织具体任务。'],'任务安排')]:
        if target in {name for name,_ in groups}:
            guide.append(item)
            guide.cell(guide.max_row,2).hyperlink=f"#'{target}'!A1"
    guide.append(['本轮工作','HTRU2有效消息容量','99个长度条件完成：77新增、22复用；69个合格。只测容量，无新攻击、下游训练或预测。鲁棒性结果保持冻结。'])
    guide.append(['结果读法','宏F1下降用百分点表示','正值表示下降；负值表示该固定评价集上提高。范围不是均值或排名。'])
    guide.append(['当前范围','分类、预测及领域计算的当前结果','各任务按各自指标汇总；历史研究和系统案例单列。详细条件及来源见后续工作表。'])
    for col,width in [('A',25),('B',42),('C',90)]: guide.column_dimensions[col].width=width
    for row in guide:
        guide.row_dimensions[row[0].row].height=48
        for cell in row:
            cell.font=Font(name='微软雅黑',size=11,bold=cell.row==1)
            cell.alignment=Alignment(vertical='top',wrap_text=True)
            if cell.row==1: cell.fill=PatternFill('solid',fgColor='EAF0F5')
    guide.sheet_view.showGridLines=False
    guide.freeze_panes='A2'
    used=set()
    for title,rows in groups:
        name=title
        i=2
        while name in used:name=title+str(i);i+=1
        used.add(name); ws=wb.create_sheet(name[:31]);headers=list(rows[0]);cols=len(headers)
        ws.append(headers)
        for row in rows: ws.append(list(row.values()))
        ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
        ws.sheet_view.showGridLines=False
        ws.print_options.horizontalCentered=True
        ws.sheet_properties.pageSetUpPr.fitToPage=True
        ws.page_setup.orientation='landscape';ws.page_setup.paperSize=ws.PAPERSIZE_A3
        ws.page_setup.fitToWidth=1;ws.page_setup.fitToHeight=0;ws.print_title_rows='1:1'
        for j,k in enumerate(headers,1):
            width= {'任务类别':20,'怎样得到结果':48,'计算规则':60,'水印改在哪里':43,'当前状态／下一步':42,'任务／数据集':32,'数据结构／新增覆盖':32,'要回答的问题':36,'用途结果':40,'已有结果':55,'主要缺项':55,'来源':50}.get(k,26 if cols<8 else 20)
            ws.column_dimensions[get_column_letter(j)].width=width
        for row in ws:
            maxlines=1
            for cell in row:
                cell.alignment=Alignment(vertical='top',wrap_text=True)
                cell.font=Font(name='微软雅黑',size=11,color='202B36')
                cell.border=Border(bottom=Side(style='hair',color='DCE2E8'))
                if cell.row==1:cell.fill=PatternFill('solid',fgColor='EAF0F5');cell.font=Font(name='微软雅黑',size=11,bold=True)
                elif cell.row%2==0:cell.fill=PatternFill('solid',fgColor='FAFBFD')
                if isinstance(cell.value,float):cell.number_format='0.000000'
                if cell.row>1 and headers[cell.column-1]=='来源':
                    cell.hyperlink=os.path.relpath(ROOT/str(cell.value),OUT);cell.font=Font(name='微软雅黑',size=10,color='175E91',underline='single')
                width=ws.column_dimensions[cell.column_letter].width
                lines=sum(max(1,math.ceil(sum(2 if ord(ch)>127 else 1 for ch in s)/(width-2))) for s in str(cell.value).split('\n'))
                maxlines=max(maxlines,lines)
            ws.row_dimensions[row[0].row].height=max(30,18*maxlines+10)
    wb.save(path)
    check=load_workbook(path,read_only=True,data_only=True)
    assert all(all(v is not None and str(v).strip() for v in row) for ws in check for row in ws.values)
    check.close()

allgroups=[]
for title,groups in SHEETS.items():
    workbook(OUT/(title+'.xlsx'),groups);allgroups.extend(groups)
workbook(OUT/'三张表_统一工作簿.xlsx',allgroups)
for title,rows in [('Farfoura新版本用途',FAR['rows']),('评价指标体系表',METRIC),('数据集与任务表',TASK),('实验结果汇总表',BYUSE),('保护条件明细',PROTECT),('正式分类评分明细',SCORE)]:
    with (OUT/(title+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
write_json(OUT/'三表内容与汇总.json',{'version':'v12','metrics':METRIC,'supplemental':SUPPLEMENT,'tasks':TASK,'task_details':TASK_DETAIL,'overview':OVERVIEW,'htru2_robustness':ROBUST,'htru2_capacity':CAP,'zero_ber_audit':ZERO_AUDIT,'farfoura_utility':FAR,'protection_summary':PROTECTION_SUMMARY,'classification':BYUSE,'electricity_baselines':K2_ROWS,'electricity_watermark':K2U_SUMMARY,'marine_heatwave':K4_DISPLAY,'sst_reconstruction':K3_DISPLAY,'zero':ZERO_SUM,'algorithms':ALG,'planned':PLANNED})
assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==sha for p,sha in SOURCES.items())
write_json(OUT/'source_manifest.json',{'files':SOURCES,'source_files_unchanged':True,'operation':'read saved results; render tables only'})
write_json(OUT/'verification.json',{'status':'PASS','protected_source_files':len(SOURCES),'protection_conditions':len(PROTECT),'formal_scores':len(SCORE),'farfoura_new_version_scores':3,'formal_classification_scores_all_versions':len(SCORE)+3,'zero_conditions':len(ZERO),'modified_eligible':192,'excluded':72,'algorithms':len(ALG),'scenarios':len(C['scenarios']),'task_scenario_rows':len(TASK),'electricity_protection_conditions':K2U['protection_completed'] if K2U else 0,'electricity_utility_scores':K2U['utility_completed'] if K2U else 0,'sst_protection_conditions':K3['protection_completed'] if K3 else 0,'sst_utility_scores':K3['utility_completed'] if K3 else 0,'mhw_protection_conditions':K4['protection_completed'] if K4 else 0,'mhw_utility_scores':K4['utility_completed'] if K4 else 0,'capacity_conditions':99,'capacity_new_conditions':77,'capacity_reused_conditions':22,'new_experiments':0,'new_training':0,'new_predictions':0,'checks':['BER equals errors / original bits','F1 differences agree with saved values','current registry counts agree','SCPW incomplete embedding excluded','legacy erroneous scores excluded','zero-watermark evidence separated','source files unchanged','Excel cells nonempty']})
print(json.dumps({'output':str(OUT),'classification':BYUSE,'sources':len(SOURCES)},ensure_ascii=False,indent=2))
