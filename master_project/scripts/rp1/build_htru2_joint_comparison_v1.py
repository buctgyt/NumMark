"""Read frozen evidence and publish a protection/utility comparison. No experiment imports."""
from pathlib import Path
from html import escape
import csv
import hashlib
import json
import math
import os
import shutil

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {}

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    path = ROOT / p
    SOURCES[p] = digest(path)
    return json.loads(path.read_text())

def protect(p):
    SOURCES[p] = digest(ROOT / p)
    return SOURCES[p]

def save(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')

C = read('configs/rp1/htru2_joint_comparison_v1.json')
OUT = ROOT / C['output']
OUT.mkdir(parents=True, exist_ok=True)
if (OUT / 'delivery_manifest.json').exists():
    raise SystemExit('Published report is frozen; use a new version for changes.')
(OUT / 'before').mkdir(exist_ok=True)
for p in ['AGENTS.md', 'configs/rp1/research_tables_current.json']:
    dest = OUT / 'before' / Path(p).name
    if not dest.exists():
        shutil.copyfile(ROOT / p, dest)
for p in ['configs/rp1/benchmark_registry_v1.json', 'configs/rp1/htru2_capacity_current.json',
          'configs/rp1/robustness_current_execution.json']:
    protect(p)
# Protect every existing capacity, closure and Farfoura utility publication/condition file.
for folder in ['rp1_htru2_capacity_20261115_v1', 'rp1_htru2_robustness_closure_20261115_v1',
               'rp1_farfoura_utility_20261115_v1']:
    for p in (ROOT / 'reports' / folder).rglob('*'):
        if p.is_file():
            protect(str(p.relative_to(ROOT)))

R = read(C['robustness'])
CAPCONF = read(C['capacity_config'])
CAP = read(C['capacity_results'])
CAPSUM = read(C['capacity_summary'])
FAR = read(C['farfoura_utility'])
AUDIT = {r['method']: r for r in read(C['cost_audit'])}
RAW = read(C['raw_quality'])
BASE = {r['family']: r for r in RAW['results']}
FAMILIES = ['LR', 'HGB', 'SVM']
for r in BASE.values():
    protect('reports/rp1_k1_baselines_20261114/htru2/candidates/' + r['candidate_id'] + '/model.joblib')
RAW_DATA = 'reports/rp1_k1_baselines_20261114/htru2/data/test.npz'
protect(RAW_DATA)
BASELINES = {r['method']: r for r in R if r['attack'] == 'baseline'}
CAP_BY = {(r['method'], r['information_bits']): r for r in CAP}
META = {r['method']: r for r in CAPCONF['methods']}
CAPTEXT = {m['method']: r['容量结论'] for m, r in zip(CAPCONF['methods'], CAPSUM['rows'])}
NAMES = {m['method']: r['算法'] for m, r in zip(CAPCONF['methods'], CAPSUM['rows'])}
NAMES.update({'CuiXu2020-k1-v7': 'CuiXu2020', 'Zhao2024-RSD-k1-v7': 'Zhao2024-RSD', 'PhiMark-k1-v9': 'PhiMark'})
ATTACKS = ['delete_random', 'noise', 'quantization']
LEVELS = {'delete_random': [.1, .3, .5, .7, .9], 'noise': [.001,.002,.005,.01,.02,.05,.1], 'quantization': [.001,.002,.005,.01,.02,.05,.1]}
ALABEL = {'delete_random': '随机删除', 'noise': '高斯噪声', 'quantization': '精度量化'}
RINDEX = {(r['method'], r['attack'], r['level']): r for r in R}
assert len(RINDEX) == 380
for r in R:
    original = read(r['source'])
    assert original['recovery'] == r['recovery']
    assert r['recovery']['ber'] == r['recovery']['errors'] / r['information_bits']

def ber(m, a, l):
    return RINDEX[m, a, l]['recovery']['ber']

def score_record(method, u, stage, source, conversion=None):
    family = u['family']
    baseline = BASE[family]['metrics']
    metrics = u['metrics']
    assert metrics['n'] == baseline['n'] == 3580
    drop = 100 * (baseline['macro_f1'] - metrics['macro_f1'])
    assert math.isclose(drop, u['macro_f1_drop_pp'], abs_tol=1e-10)
    assert math.isclose(100 * (baseline['accuracy'] - metrics['accuracy']), u['accuracy_drop_pp'], abs_tol=1e-10)
    if stage == 'S1':
        expected = digest(ROOT / ('reports/rp1_k1_baselines_20261114/htru2/candidates/' + BASE[family]['candidate_id'] + '/model.joblib'))
        assert u['model_sha256'] == expected
        assert u['fit_count'] == 0
    if conversion is not None:
        cd = 100 * (baseline['macro_f1'] - conversion['macro_f1'])
        incremental = 100 * (conversion['macro_f1'] - metrics['macro_f1'])
        assert math.isclose(cd + incremental, drop, abs_tol=1e-10)
    else:
        cd = incremental = None
    changed = u.get('prediction_changed_count')
    paired_source = None
    if changed is None:
        paired_source = str(Path(source).parent / 'watermarked' / family / 'paired_predictions.csv')
        assert protect(paired_source) == u['prediction_file_sha256']
        with (ROOT / paired_source).open(newline='') as f:
            paired = list(csv.DictReader(f))
        assert len(paired) == 3580
        changed = sum(r['original_prediction'] != r['candidate_prediction'] for r in paired)
    return {'method': method, 'name': NAMES[method], 'stage': stage, 'family': family,
            'original_macro_f1': baseline['macro_f1'], 'macro_f1': metrics['macro_f1'],
            'macro_f1_drop_pp': drop, 'original_accuracy': baseline['accuracy'], 'accuracy': metrics['accuracy'],
            'accuracy_drop_pp': u['accuracy_drop_pp'], 'prediction_changed_count': changed,
            'prediction_change_percent': 100*changed/3580, 'paired_prediction_source': paired_source,
            'confusion_matrix': metrics['confusion_matrix'], 'per_class': metrics['per_class'],
            'conversion_drop_pp': cd, 'drop_vs_conversion_pp': incremental, 'source': source}

JOINT, EXCLUDED, SCORES, COSTS, ALIGN = [], [], [], [], []
for m in CAPCONF['methods']:
    method = m['method']
    d = read(m['source_result'])
    cap = CAP_BY[method, m['original_length']]
    assert cap['status'] == 'reused' and cap['source_result'] == m['source_result']
    assert cap['source_carrier'] == m['source_carrier']
    carrier_hash = protect(m['source_carrier'])
    assert carrier_hash == m['source_hashes'][m['source_carrier']]
    assert d['dataset'] == 'htru2' and d['stage'] == 'S1' and d['alpha'] == .01
    if not cap['eligible']:
        EXCLUDED.append({'算法': NAMES[method], '配置': 'HTRU2／S1／α=0.01', '消息位数': m['original_length'],
                         '无攻击BER': d['recovery']['ber'], '用途评价': '不纳入：无攻击存在误码', '容量结论': CAPTEXT[method], '来源': m['source_result']})
        continue
    b = BASELINES[method]
    assert not b['zero'] and b['source'] == m['source_result'] and b['recovery'] == cap['recovery']
    assert b['information_bits'] == m['original_length']
    if method == 'Farfoura-rowwise64-v2':
        assert FAR['carrier_sha256'] == carrier_hash == d['watermarked_sha256']
        utilities = FAR['results']
        source = C['farfoura_utility']
        controls = {u['family']: u['conversion_metrics'] for u in utilities}
    else:
        utilities = d['watermark_results']
        source = m['source_result']
        assert carrier_hash == d['input_checks']['csv_sha256']
        controls = {u['family']: u['metrics'] for u in d.get('representation_results', [])}
        if d.get('representation_identity_preserved'):
            controls = {f: BASE[f]['metrics'] for f in FAMILIES}
    assert len(utilities) == 3
    us = [score_record(method, u, 'S1', source, controls.get(u['family'])) for u in utilities]
    SCORES.extend(us)
    rec = {'method': method, 'name': NAMES[method], 'information_bits': m['original_length'],
           'nrmse': cap['budget']['nrmse'], 'modified_cells': cap['modified_cells'], 'total_cells': cap['total_cells'],
           'modified_fraction': cap['modified_fraction'], 'baseline_ber': cap['recovery']['ber'], 'utility': us,
           'attacks': {a: [{'level': l, 'ber': ber(method,a,l)} for l in LEVELS[a]] for a in ATTACKS},
           'capacity_conclusion': CAPTEXT[method],
           'minimum_tested_retention': min(r['actual_retained_fraction'] for r in R if r['method']==method and r['attack'] in ['baseline','delete_random'] and r['recovery']['ber']==0),
           'source': m['source_result'], 'utility_source': source, 'source_carrier': m['source_carrier'], 'carrier_sha256': carrier_hash}
    JOINT.append(rec)
    if method == 'Farfoura-rowwise64-v2':
        cost = {'专用辅助JSON字节': d['side_bytes'], '额外完整ID登记字节': 0,
                '格转换后的原生修改数': d['embedding']['changed_tick_cells'], '辅助内容': '640条合格记录ID；密钥、字段序与格距另行登记。'}
    else:
        cost = AUDIT[method]['cost']
    COSTS.append({'算法': NAMES[method], '消息位数': m['original_length'], '实际NRMSE': rec['nrmse'],
                  '全部数值修改比例（%）': 100*rec['modified_fraction'],
                  '格转换后的原生修改数': cost['格转换后的原生修改数'],
                  '专用辅助文件（字节）': cost['专用辅助JSON字节'], '删除接收器完整ID登记（字节）': cost['额外完整ID登记字节'],
                  '接收依赖': cost['辅助内容']})
    ALIGN.append({'算法': NAMES[method], '具体版本': method, '保护与容量原长度来源': m['source_result'],
                  '用途来源': source, '共同载体': m['source_carrier'], '载体SHA256': carrier_hash,
                  '核对结果': '同一S1载体、同一原始消息长度；三个固定原模型一致'})
assert len(JOINT) == 16 and len(EXCLUDED) == 6 and len(SCORES) == 48

# Include every available same-alpha S2 condition, with its own gate. Do not join its scores to S1 attacks.
S2ROWS, S2SCORES = [], []
for m in CAPCONF['methods']:
    method = m['method']
    p = m['source_result'].replace('/S1/', '/S2/')
    if p == m['source_result']:
        S2ROWS.append({'算法': NAMES[method], '消息位数': m['original_length'], '状态': '新版本未开展训练用途',
                       '无攻击BER': '未开展', 'LR宏F1下降（百分点）': '未开展', 'HGB宏F1下降（百分点）': '未开展',
                       'SVM宏F1下降（百分点）': '未开展', '来源': '新版本暂无S2结果'})
        continue
    d = read(p)
    assert d['stage']=='S2' and d['alpha']==.01
    eligible = d['recovery']['ber']==0 and d['input_checks']['budget_pass'] and d['input_checks']['constraints_pass'] and d.get('utility_gate',{}).get('eligible',True)
    row = {'算法': NAMES[method], '消息位数': m['original_length'], '状态': '已评价' if eligible else '不纳入：无攻击存在误码', '无攻击BER': d['recovery']['ber']}
    if eligible:
        controls = {u['family']:u['metrics'] for u in d.get('representation_results',[])}
        if d.get('representation_identity_preserved'):
            controls = {f:BASE[f]['metrics'] for f in FAMILIES}
        for u in d['watermark_results']:
            score = score_record(method,u,'S2',p,controls.get(u['family']))
            S2SCORES.append(score)
            row[u['family']+'宏F1下降（百分点）'] = score['macro_f1_drop_pp']
    else:
        row.update({f+'宏F1下降（百分点）':'不纳入' for f in FAMILIES})
    row['来源']=p
    S2ROWS.append(row)

ZERO=[]
for method,b in BASELINES.items():
    if not b['zero']: continue
    d=read(b['source'])
    assert d['utility_identity_preserved'] and d['input_checks']['modified_cells']==0
    cost=AUDIT[method]['cost']
    conclusion={'CuiXu2020-k1-v7':'特征退化：原特征全0；本例不用于证明优异鉴别或鲁棒性。',
                'Zhao2024-RSD-k1-v7':'19档攻击BER均为1；保存近原值等价证书，当前配置不支持攻击后恢复。',
                'PhiMark-k1-v9':'删除五档BER均0；噪声及量化均有误码。依据固定公开源码适配。'}[method]
    ZERO.append({'算法': NAMES[method], '消息位数':32, '无攻击BER':b['recovery']['ber'],
                 '用途结果':'输入逐值不变；复用原始三个模型结果', '数值修改数':0,
                 '删除90% BER':ber(method,'delete_random',.9), '噪声0.01 BER':ber(method,'noise',.01),
                 '量化0.01 BER':ber(method,'quantization',.01), '专用辅助文件（字节）':cost['专用辅助JSON字节'],
                 '结论':conclusion, '来源':b['source']})

BYMETHOD={r['method']:r for r in JOINT}
unchanged=[r['name'] for r in JOINT if all(u['prediction_changed_count']==0 for u in r['utility'])]
deletion_zero=[r['name'] for r in JOINT if all(x['ber']==0 for x in r['attacks']['delete_random'])]
stats={f:{'n':16,'changed_conditions':sum(u['prediction_changed_count']>0 for u in SCORES if u['family']==f),
          'max_changed_records':max(u['prediction_changed_count'] for u in SCORES if u['family']==f),
          'min_f1_drop_pp':min(u['macro_f1_drop_pp'] for u in SCORES if u['family']==f),
          'max_f1_drop_pp':max(u['macro_f1_drop_pp'] for u in SCORES if u['family']==f)} for f in FAMILIES}
assert len(unchanged)==5 and len(deletion_zero)==8
CONCLUSIONS=[
 {'研究判断':'水印可恢复是用途评价的前提。', '已有证据':'22种修改型的固定S1配置中，16种无攻击BER=0并完成用途评价；另6种有误码，保留原因并退出本组用途比较。', '研究含义':'无攻击兼容性与攻击后鲁棒性必须分开报告。'},
 {'研究判断':'本组分类变化集中在少数记录，且不同分类器响应不同。', '已有证据':f'16种修改型中，LR类别预测全部不变；HGB有{stats["HGB"]["changed_conditions"]}种发生变化，每种最多9/3580条；SVM仅QIM改变1条。HGB宏F1最大下降{stats["HGB"]["max_f1_drop_pp"]:.4f}个百分点。', '研究含义':'保留三个模型的单独结果；宏F1与类别输出变化同时报告。尚未设用途可接受阈值，本组结论是量化变化。'},
 {'研究判断':'分类结果不变，仍可能出现明显水印误码。', '已有证据':'Huang2009、WATERMILL、NSHGW、Hu2009、Farfoura的三个模型类别预测均不变；这五种方法在噪声β=0.01时均出现误码。Farfoura在最小噪声β=0.001时BER已为0.46875。', '研究含义':'数据用途保持和水印保护能力提供不同证据，不能用其中一个替代另一个。'},
 {'研究判断':'删除耐受与数值扰动耐受表现不同。', '已有证据':'8种修改型在五档随机删除中BER均为0；全部16种修改型在噪声β=0.01时BER非零。SCPW实际NRMSE为0.000539，删除五档BER为0，但最小噪声与量化档BER分别为0.453125、0.375。', '研究含义':'按攻击类型给出结论；解释删除结果时同时交代载体覆盖、分组定位和辅助信息。'},
 {'研究判断':'更长消息的无攻击恢复能力，尚未与其用途和鲁棒性联测。', '已有证据':'QIM、HGW、NSHGW、SCPW在1024位仍合格；Li-T和Li2005已测最大合格长度512位，WATERMILL和SDHSW为256位，Farfoura为64位。当前联合对照使用原32/64位载体。', '研究含义':'容量结论单列；1024位无攻击BER=0不能写成1024位抗攻击或用途保持。固定接口的32/64位只是已验证长度。'},
 {'研究判断':'零水印保持输入数值，但其保护表现需要单独判断。', '已有证据':'三种零水印输入均不变。PhiMark删除五档BER为0、数值扰动有误码；Zhao2024-RSD在19档攻击中BER均为1；CuiXu2020存在特征退化。', '研究含义':'零水印单列用途证据、消息恢复结果和辅助信息；不与修改型混排“用途最佳”。'}
]
S2STAT={f:{'conditions':sum(u['family']==f for u in S2SCORES),
           'min_drop_pp':min(u['macro_f1_drop_pp'] for u in S2SCORES if u['family']==f),
           'max_drop_pp':max(u['macro_f1_drop_pp'] for u in S2SCORES if u['family']==f)} for f in FAMILIES}
LEAD='HTRU2已形成同一配置下的保护—用途证据：分类变化主要集中在少数记录，但水印对数值扰动的敏感程度明显不同。应按用途变化、攻击类型和接收成本分别作出判断。'
SCOPE='主对照采用HTRU2的3580条评价记录、8个数值字段，α=0.01。水印修改评价输入，LR、HGB、RBF-SVM均使用已保存的原始模型；不使用水印数据重新训练。用途分数取无攻击水印输入，攻击只评价消息恢复。'
CAPNOTE='容量列来自独立的无攻击长度扫描，固定预算B=0.01。它不是主表32/64位载体的攻击或分类结果；“至少1024位”表示测试上限仍合格，“已测最大”只指登记网格。'
ANCHORNOTE='主表选删除90%作为已定网格的高强度端点，噪声和量化取β=0.01作为共同阅读档位。噪声标准差为β×训练字段标准差；量化步长同样按该尺度定义，两者不代表相同攻击失真。完整19档见图和附表。'
FULL_SCOPE={'dataset':'htru2','stage':'S1','alpha':.01,'shape':[3580,8], 'modified_admitted':16,
            'modified_excluded':6,'zero_watermarks':3,'s1_scores':48,'s2_scores':len(S2SCORES),
            'attack_scores':361,'capacity_conditions':99,'new_experiments':0,'new_predictions':0,'new_training':0}

def fmt(v, digits=4):
    return '0' if v == 0 else f'{v:.{digits}f}'

MAIN=[]
for r in JOINT:
    u={x['family']:x for x in r['utility']}
    MAIN.append({'算法':r['name'], '消息位数':r['information_bits'], '实际NRMSE':r['nrmse'],
                 'LR宏F1下降（百分点）':u['LR']['macro_f1_drop_pp'], 'HGB宏F1下降（百分点）':u['HGB']['macro_f1_drop_pp'],
                 'SVM宏F1下降（百分点）':u['SVM']['macro_f1_drop_pp'],
                 '删除90% BER':ber(r['method'],'delete_random',.9), '噪声0.01 BER':ber(r['method'],'noise',.01),
                 '量化0.01 BER':ber(r['method'],'quantization',.01)})
CAPROWS=[{'算法':r['name'],'联合对照消息位数':r['information_bits'],'独立容量结果':r['capacity_conclusion'],
          '已测最小BER为0保留比例（%）':100*r['minimum_tested_retention']} for r in JOINT]
UTILROWS=[]
for u in SCORES+S2SCORES:
    UTILROWS.append({'算法':u['name'],'用途场景':'模型输入用途' if u['stage']=='S1' else '训练用途','模型':u['family'],
                     '原始宏F1':u['original_macro_f1'],'水印宏F1':u['macro_f1'],'宏F1下降（百分点）':u['macro_f1_drop_pp'],
                     '原始准确率':u['original_accuracy'],'水印准确率':u['accuracy'], '准确率下降（百分点）':u['accuracy_drop_pp'],
                     '类别改变条数':u['prediction_changed_count'],'类别改变比例（%）':u['prediction_change_percent'],
                     '转换对照宏F1下降（百分点）':u['conversion_drop_pp'] if u['conversion_drop_pp'] is not None else '无独立转换步骤',
                     '相对转换对照宏F1下降（百分点）':u['drop_vs_conversion_pp'] if u['drop_vs_conversion_pp'] is not None else '无独立转换步骤',
                     '来源':u['source']})
ATTACKROWS=[{'算法':NAMES[r['method']],'具体版本':r['method'],'类型':'零水印' if r['zero'] else '修改型','消息位数':r['information_bits'],
             '攻击':ALABEL.get(r['attack'],'无攻击'),'强度':r['level'],'误码数':r['recovery']['errors'],'BER':r['recovery']['ber'],
             '实际保留比例':r['actual_retained_fraction'],'来源':r['source']} for r in R]
BASE_ROWS=[{'模型':f,'原始宏F1':BASE[f]['metrics']['macro_f1'],'原始准确率':BASE[f]['metrics']['accuracy'],
            '原始正类召回率':BASE[f]['metrics']['per_class'][1]['recall'],'评价记录数':3580} for f in FAMILIES]
CLASSROWS=[{'算法':u['name'],'场景':u['stage'],'模型':u['family'],'类别':p['label'],'支持数':p['support'],
            '精确率':p['precision'],'召回率':p['recall'],'F1':p['f1']} for u in SCORES+S2SCORES for p in u['per_class']]

# Full-grid scientific figure; no method-specific annotation or marker.
os.environ.setdefault('MPLCONFIGDIR','/tmp/rp1_joint_mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
(OUT/'figures').mkdir(exist_ok=True)
order=[r['method'] for r in JOINT]
matrix=np.array([[ber(m,a,l) for a in ATTACKS for l in LEVELS[a]] for m in order])
fm=np.array([[next(u['macro_f1_drop_pp'] for u in r['utility'] if u['family']==f) for f in FAMILIES] for r in JOINT])
fig,axs=plt.subplots(1,2,figsize=(17,9),gridspec_kw={'width_ratios':[19,4]},layout='constrained')
im=axs[0].imshow(matrix,vmin=0,vmax=1,cmap='YlOrRd',aspect='auto')
axs[0].set_yticks(range(16),[r['name']+f' ({r["information_bits"]}b)' for r in JOINT])
ticks=[f'{int(l*100)}%' for l in LEVELS['delete_random']]+[str(l) for a in ['noise','quantization'] for l in LEVELS[a]]
axs[0].set_xticks(range(19),ticks,rotation=60)
axs[0].set_title('Message recovery after attack: BER\nDeletion (5 levels) | Gaussian noise (7) | Quantization (7)',pad=14)
for v in [4.5,11.5]:axs[0].axvline(v,color='#333',linewidth=1.5)
for i in range(16):
    for j in range(19):
        axs[0].text(j,i,'0' if matrix[i,j]==0 else f'{matrix[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if matrix[i,j]>.65 else '#222')
fig.colorbar(im,ax=axs[0],shrink=.5,label='BER (original message bits)')
lim=max(abs(fm.min()),abs(fm.max()))
im2=axs[1].imshow(fm,cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),aspect='auto')
axs[1].set_xticks(range(3),['LR','HGB','RBF-SVM'],rotation=45)
axs[1].set_yticks([])
axs[1].set_title('Classification before attack\nMacro-F1 drop (percentage points)',pad=14)
for i in range(16):
    for j in range(3):axs[1].text(j,i,'0' if fm[i,j]==0 else f'{fm[i,j]:+.3f}',ha='center',va='center',fontsize=9,color='white' if abs(fm[i,j]) > .7*lim else '#222')
fig.colorbar(im2,ax=axs[1],shrink=.5,label='Positive = lower F1')
fig.suptitle('HTRU2 | Fixed original models | 3,580 test records | Embedding budget 0.01',fontsize=15)
for ext in ['png','pdf']:fig.savefig(OUT/'figures'/('protection_utility_full_grid.'+ext),dpi=180)
plt.close(fig)
save(OUT/'plot_series.json',{'methods':order,'attack_columns':[(a,l) for a in ATTACKS for l in LEVELS[a]],'ber':matrix.tolist(),'families':FAMILIES,'f1_drop_pp':fm.tolist(),'hu2009_point_annotation':False})

CSS='''body{font:16px/1.65 "Microsoft YaHei","Noto Sans CJK SC",sans-serif;color:#22303b;background:#f5f7fa;margin:0}main{max-width:1320px;margin:auto;padding:28px}h1{color:#111;font-size:30px;margin:4px 0 12px}h2{font-size:22px;color:#172738}p{margin:10px 0}a{color:#136ab0}section,details{background:white;padding:20px 24px;margin:18px 0;border:1px solid #dde4ec;border-radius:10px}.lead{border-left:5px solid #20736a;background:#edf8f5;padding:16px 20px}.wrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px 10px;border-bottom:1px solid #dfe5eb;text-align:left;vertical-align:top}th{background:#edf2f7;color:#162c40;white-space:normal}td{font-variant-numeric:tabular-nums}tr:nth-child(even){background:#fafbfd}.muted{color:#536576;font-size:14px}summary{cursor:pointer;font-weight:bold}img{width:100%;height:auto}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.card{padding:14px;border:1px solid #dce6eb;border-radius:8px}.card strong{font-size:24px;color:#166c63}@media(max-width:750px){main{padding:12px}.cards{grid-template-columns:1fr}section{padding:12px}h1{font-size:24px}}@media print{body{background:white}main{padding:0}section{break-inside:avoid}details{display:none}.onepage{font-size:12px;line-height:1.5}.onepage h1{font-size:23px}.onepage section{padding:8px 12px;margin:9px 0}.onepage table{font-size:11px}@page{size:A4 landscape;margin:12mm}}'''
def link(path,label):
    return '<a href="'+escape(os.path.relpath(ROOT/path,OUT),quote=True)+'">'+escape(label)+'</a>'
for font in ['NotoSansSC-Regular.ttf', 'NotoSansSC-Bold.ttf']:
    protect('artifacts/ppt_background/assets/'+font)
CSS += '''@font-face{font-family:JointSC;src:url('../../artifacts/ppt_background/assets/NotoSansSC-Regular.ttf')}@font-face{font-family:JointSC;font-weight:700;src:url('../../artifacts/ppt_background/assets/NotoSansSC-Bold.ttf')}body{font-family:JointSC,"Microsoft YaHei",sans-serif}@media print{.onepage{font-size:11px;line-height:1.4}.onepage h2{font-size:15px;margin:5px 0}.onepage h1{margin:0 0 6px}.onepage p{margin:5px 0}.onepage .lead{padding:8px 12px}.onepage section{margin:7px 0;padding:7px 10px}.onepage table{font-size:10.5px;table-layout:fixed}.onepage th,.onepage td{padding:6px}.onepage th:nth-child(1){width:24%}.onepage th:nth-child(2){width:47%}.onepage th:nth-child(3){width:29%}}'''
def table(rows):
    headers=list(rows[0])
    s='<div class="wrap"><table><thead><tr>'+''.join('<th>'+escape(h)+'</th>' for h in headers)+'</tr></thead><tbody>'
    for row in rows:
        s+='<tr>'
        for k in headers:
            value=row[k]
            if isinstance(value,float):txt=fmt(value,6 if ('NRMSE' in k or k=='BER' or ' BER' in k or k=='无攻击BER') else 4)
            else:txt=str(value)
            cell=link(value,'查看来源') if k=='来源' and isinstance(value,str) and (ROOT/value).is_file() else escape(txt)
            s+='<td>'+cell+'</td>'
        s+='</tr>'
    return s+'</tbody></table></div>'
def section(title,body):return '<section><h2>'+escape(title)+'</h2>'+body+'</section>'
def paragraph(t):return '<p>'+escape(t)+'</p>'
def details(title,body):return '<details><summary>'+escape(title)+'</summary>'+body+'</details>'
def page(title,body,onepage=False):
    (OUT/(title+'.html')).write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title><style>'+CSS+'</style><main'+(' class="onepage"' if onepage else '')+'><h1>'+title+'</h1>'+body+'</main></html>')

interpretation='宏F1下降=原始分数−水印分数，单位为百分点；负值表示该固定评价集上分数提高。它不等于性能稳定提高。类别不变只说明硬分类输出相同，未评价概率或决策分数。'
costnote='修改比例包含整数格等数值表示转换；多数方法修改75%的数值单元，并不表示75%的单元都独立携带消息。专用辅助文件和删除接收器完整ID登记分开列示，未包含公共密钥、字段序、尺度及存储封装，不作为统一总成本排名。'
trainingnote='训练用途修改训练集，按原定超参数重新训练，再在干净的3580条评价记录上评分。下表复用α=0.01的21个已有保护条件：16个通过、5个误码；新Farfoura没有S2结果。其载体是训练集，不与主表S1的攻击或容量结果合并。'
research_paragraph='在HTRU2已知类别识别任务中，固定α=0.01、原始分类模型及32/64位消息后，16种修改型配置通过无攻击恢复与数据约束检查。LR的类别预测均保持不变，HGB在11种配置中发生类别变化、每种最多9条，RBF-SVM仅在QIM配置下改变1条。五种修改型保持三个模型的全部类别预测，但在噪声β=0.01下仍出现消息误码；八种修改型在五档随机删除中均无误码，而全部16种修改型在该噪声档均有误码。这些结果说明，分类用途变化、删除耐受和数值扰动耐受描述了不同方面，需联合报告。容量扫描进一步给出不同消息长度的无攻击恢复结果；更长消息的用途与鲁棒性尚未评价。'
body='<div class="lead">'+paragraph(LEAD)+paragraph('本轮已完成已有结果整理，无新增嵌入、提取、攻击、训练或预测。')+'</div>'
body+='<p>'+link(C['output']+'/HTRU2_研究结论一页版.html','先看一页结论')+' · '+link(C['output']+'/HTRU2_保护—用途联合对照.xlsx','下载Excel')+'</p>'
body+=section('本组在回答什么',paragraph('同一份水印数据，既能恢复消息，又能保持分类用途吗？遭到删除或数值扰动后，消息还能恢复吗？')+paragraph(SCOPE)+'<div class="cards"><div class="card"><strong>16种修改型</strong><br>同载体保护与用途对齐</div><div class="card"><strong>3种零水印</strong><br>复用原始用途证据、单列</div><div class="card"><strong>6种误码配置</strong><br>保留原因、不计用途结论</div></div>')
body+=section('可以写入研究结果的判断',table(CONCLUSIONS))
body+=section('同一配置的保护—用途主对照',paragraph('以下16种配置无攻击BER均为0。三列宏F1分别呈现模型差异，不求平均或综合排名。')+paragraph(ANCHORNOTE)+table(MAIN)+paragraph(interpretation))
body+=section('完整攻击梯度与分类变化',paragraph('左侧为攻击后BER，右侧为无攻击水印输入的宏F1下降；同一行使用同一初始水印载体。')+'<a href="figures/protection_utility_full_grid.pdf"><img src="figures/protection_utility_full_grid.png" alt="HTRU2全部16种修改型的19档攻击BER和三个模型宏F1下降"></a>')
body+=section('消息容量与已测保留比例',paragraph(CAPNOTE)+table(CAPROWS)+paragraph('保留比例按随机删行后的实际保留数计算，含100%无攻击基线；仅指已测网格，不是连续截取或精确临界点。'))
body+=section('零水印单列',table(ZERO)+paragraph('三种零水印均为32位；没有容量扫描。输入不变所对应的用途结果是原始结果复用，不计新增模型评分。'))
body+=details('未进入本组用途比较的6种配置',table(EXCLUDED))
body+=details('辅助信息、数值修改及转换对照',paragraph(costnote)+table(COSTS)+paragraph('转换对照仅执行数值表示转换，不嵌入消息。用途明细同时给出“原始→转换”和“转换→水印”的宏F1差，区分转换与嵌入步骤；主表记录两者合计影响。')+table([r for r in UTILROWS if r['用途场景']=='模型输入用途']))
body+=details('已有训练用途结果（S2）',paragraph(trainingnote)+table(S2ROWS))
body+=details('原始任务表现与逐类结果',paragraph('任务为脉冲星候选二分类，输入为8个数值特征。评价集正类328条、负类3252条；主指标对两类F1等权平均。多数类参照宏F1为0.475995。')+table(BASE_ROWS)+table(CLASSROWS))
body+=details('全部19档攻击及无攻击明细',table(ATTACKROWS))
body+=details('版本、载体与证据来源',table(ALIGN)+paragraph('消息、密钥、攻击种子及算法参数沿用各冻结配置；本轮不调整参数。QIM与NSHGW删除评分使用已批准的修正接收器结果；Farfoura使用逐记录v2及同载体新用途结果。')+paragraph('原始算法依赖和历史机制审查继续保留在来源报告。')+'<p>'+link('reports/rp1_htru2_robustness_closure_20261115_v1/HTRU2_鲁棒性最终汇总.html','鲁棒性最终报告')+' · '+link('reports/rp1_htru2_capacity_20261115_v1/HTRU2_有效消息容量结果.html','容量报告')+' · '+link('reports/rp1_htru2_zero_ber_audit_20261115_v1/HTRU2_全零BER复查.html','已有机制审查')+'</p>')
body+=section('建议采用的研究表述',paragraph(research_paragraph)+paragraph('下一步先将这组结论写入研究内容一、二的结果分析；扩展实验应针对尚未覆盖的数据结构或用途场景，不再为本组重复生成分数。'))
page('HTRU2_保护—用途联合对照',body)
one='<div class="lead">'+paragraph(LEAD)+'</div>'+paragraph(SCOPE)
one+=section('六条研究结论',table(CONCLUSIONS))
one+=section('结论适用范围',paragraph('主对照为HTRU2、S1、α=0.01和原32/64位消息。训练用途、容量长度扫描分别单列。宏F1下降表示本次固定评价集的变化，未设“满足用途要求”的阈值。'))
one+='<p>'+link(C['output']+'/HTRU2_保护—用途联合对照.html','查看完整联合对照及全部证据')+'</p>'
page('HTRU2_研究结论一页版',one,True)

SHEETS={'阅读说明':[{'项目':'评价范围','说明':SCOPE},{'项目':'主表档位','说明':ANCHORNOTE},{'项目':'容量','说明':CAPNOTE},{'项目':'训练用途','说明':trainingnote},{'项目':'分数含义','说明':interpretation},{'项目':'辅助成本','说明':costnote}],
        '研究结论':CONCLUSIONS,'保护用途主对照':MAIN,'容量与保留比例':CAPROWS,'零水印':ZERO,
        '未进入用途比较':EXCLUDED,'接收成本与数据修改':COSTS,'用途评分与转换对照':UTILROWS,
        '训练用途单列':S2ROWS,'原始基线':BASE_ROWS,'逐类结果':CLASSROWS,'完整攻击明细':ATTACKROWS,'版本载体对齐':ALIGN}
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
wb=Workbook();wb.remove(wb.active)
for title,rows in SHEETS.items():
    ws=wb.create_sheet(title);headers=list(rows[0]);ws.append(headers)
    for row in rows:ws.append([row[h] for h in headers])
    ws.freeze_panes='B2';ws.auto_filter.ref=ws.dimensions;ws.sheet_view.showGridLines=False
    ws.page_setup.orientation='landscape';ws.page_setup.paperSize=ws.PAPERSIZE_A3;ws.page_setup.fitToWidth=1;ws.page_setup.fitToHeight=0
    ws.sheet_properties.pageSetUpPr.fitToPage=True;ws.print_title_rows='1:1'
    for j,h in enumerate(headers,1):
        ws.column_dimensions[get_column_letter(j)].width=70 if h in ['说明','已有证据','来源','保护与容量原长度来源','共同载体','用途来源'] else 42 if h in ['研究判断','研究含义','接收依赖','结论','独立容量结果'] else 23
    for row in ws:
        lines=1
        for cell in row:
            cell.font=Font(name='微软雅黑',size=11,bold=cell.row==1)
            cell.alignment=Alignment(vertical='top',wrap_text=True)
            if cell.row==1:cell.fill=PatternFill('solid',fgColor='E9F0F5')
            elif cell.row%2==0:cell.fill=PatternFill('solid',fgColor='F8FAFC')
            if isinstance(cell.value,float):cell.number_format='0.000000'
            width=ws.column_dimensions[cell.column_letter].width
            lines=max(lines,math.ceil(sum(2 if ord(ch)>127 else 1 for ch in str(cell.value))/(width-2)))
        ws.row_dimensions[row[0].row].height=max(36,18*lines+6)
    with (OUT/(title+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=headers);w.writeheader();w.writerows(rows)
wb.save(OUT/'HTRU2_保护—用途联合对照.xlsx')
save(OUT/'joint_results.json',{'scope':FULL_SCOPE,'modified':JOINT,'excluded':EXCLUDED,'zero':ZERO,'s2_rows':S2ROWS,'utility_scores':SCORES+S2SCORES,'costs':COSTS,'alignment':ALIGN,'conclusions':CONCLUSIONS,'statistics':stats,'s2_statistics':S2STAT,'unchanged_predictions':unchanged,'all_deletion_zero':deletion_zero})
save(OUT/'display_tables.json',SHEETS)
save(OUT/'research_conclusions.json',{'lead':LEAD,'scope':SCOPE,'conclusions':CONCLUSIONS,'research_paragraph':research_paragraph,'verification_status':'ANALYZED'})
save(OUT/'statistical_interpretation.json',{'verification_status':'ANALYZED','new_experiments':0,'checks':[
 {'type':'Simpson paradox','handling':'三个模型与S1/S2分别报告，不合并均值。'},
 {'type':'Ecological fallacy','handling':'只描述本固定条件与模型，不推断所有数据集。'},
 {'type':'Berkson paradox','handling':'说明BER门槛；6种不合格S1配置保留。'},
 {'type':'Collider bias','handling':'不拟合保护—用途相关模型，不由筛选样本推断因果相关。'},
 {'type':'Base rate neglect','handling':'列正负类数、宏F1、准确率和逐类结果。'},
 {'type':'Regression to mean','handling':'不重复选择极端结果；负下降不表述为稳定改善。'},
 {'type':'Survivorship bias','handling':'列出未纳入的S1/S2条件和新Farfoura未做S2。'},
 {'type':'Look-elsewhere effect','handling':'保留361攻击、全部合格模型评分，主表档位有固定阅读规则。'},
 {'type':'Forking paths','handling':'不改变既有配置与分数；容量长度和训练场景单列。'},
 {'type':'Correlation vs causation','handling':'不从跨算法差异推断失真、辅助信息对性能的独立因果作用。'},
 {'type':'Reverse causality','handling':'流程明确为修改输入后固定模型评分；不提出跨方法因果机制。'}]})
protect('scripts/rp1/build_htru2_joint_comparison_v1.py')
assert all(digest(ROOT/p)==sha for p,sha in SOURCES.items())
save(OUT/'source_manifest.json',{'operation':'read_only_synthesis','files':SOURCES,'unchanged':True})
print(json.dumps({'output':str(OUT),'scope':FULL_SCOPE,'statistics':stats,'s2_statistics':S2STAT,'protected_files':len(SOURCES)},ensure_ascii=False,indent=2))
