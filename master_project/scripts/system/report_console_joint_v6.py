#!/usr/bin/env python3
"""Read-only numerical verification and report; never embeds, attacks or trains."""
import csv
from datetime import datetime
from decimal import Decimal
import io
import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault('MPLCONFIGDIR','/tmp/datamark-v6-mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from watermark.system.console_api.storage import Store, sha
from watermark.system.console_api.robustness_storage import RobustnessStore
from watermark.system.console_api.utility_storage import UtilityStore

OUT=ROOT/'reports/system_maintenance/console_joint_v6'
report=json.loads((OUT/'wine_results.json').read_text())
config=report['protocol'];plan=report['plan'];task=report['task'];limit=report['admission']['utility_absolute_rmse_increase_max']
store=Store(Path(report['source_store']));rs=RobustnessStore(store);us=UtilityStore(store)


def table(raw):
    rows=list(csv.reader(io.StringIO(raw.decode('utf-8-sig'))))
    return rows[0],[r for r in rows[1:] if r]


def close(a,b):
    assert math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-10),(a,b)


def ber(message,bits):
    return sum(i>=len(bits) or bits[i] is None or int(t)!=bits[i] for i,t in enumerate(message))/len(message)


def rmse(y,p):return float(np.sqrt(np.mean((np.asarray(y)-np.asarray(p))**2)))


def independent_tree_predict(model,x):
    """Traverse every saved tree independently of online vectorized predictor."""
    x=np.asarray(x,dtype=np.float32)
    result=[]
    for row in x:
        total=0.
        for t in model['trees']:
            node=0
            while t['left'][node]!=-1:
                node=t['left'][node] if row[t['feature'][node]]<=t['threshold'][node] else t['right'][node]
            total+=t['value'][node]
        result.append(total/len(model['trees']))
    return np.asarray(result)


def dump_csv(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
        for r in rows:
            w.writerow({k:('未执行（前置排除）' if r.get('前置检查')=='排除' else '未测') if v is None else v for k,v in r.items()})


def md_table(rows,columns=None):
    columns=columns or list(rows[0])
    def cell(v):
        if v is None:return '未测'
        if isinstance(v,float):return f'{v:.6g}'
        return str(v).replace('|','／').replace('\n','；')
    return '| '+' | '.join(columns)+' |\n|'+ '|'.join(['---']*len(columns))+'|\n'+''.join('| '+' | '.join(cell(r[k]) for k in columns)+' |\n' for r in rows)


original=store.raw_dataset(plan['dataset']['id'])
assert sha(original)==plan['dataset']['sha256']
assert original==(OUT/'wine_original.csv').read_bytes()
h,raw=table(original); col=h.index('alcohol'); target=h.index('quality')
model=json.loads(us.artifact(task['id'],'model.json'));tr=model['training_rows'];te=model['evaluation_rows']
assert tr==report['selection']['input_training_rows'] and te==report['selection']['input_evaluation_rows']
assert not set(tr)&set(te)
features=task['condition']['features'];fc=[h.index(f) for f in features]
x=np.asarray([[float(raw[i][j]) for j in fc] for i in te]);y=np.asarray([float(raw[i][target]) for i in te])
pred0=independent_tree_predict(model,x)
base_rmse=rmse(y,pred0);close(base_rmse,task['metrics']['original']['rmse'])
constant=float(np.mean([float(raw[i][target]) for i in tr]));close(rmse(y,np.full(len(te),constant)),task['metrics']['constant_baseline']['rmse'])
close(1-float(np.sum((y-pred0)**2))/float(np.sum((y-y.mean())**2)),task['metrics']['original']['r2'])
assert base_rmse<=task['metrics']['constant_baseline']['rmse']*.9
assert task['metrics']['original']['r2']>=.25
assert limit==base_rmse*.01

totals=dict(candidate_rows=0,embeddings=0,attack_conditions=0,utility_evaluations=0,unsupported_attack_cells=0)
rows=[];attack_rows=[];measurements={};selections={}
for row in report['all_conditions']['rows']:
    c=row['candidate'];identity=row['execution_id'];totals['candidate_rows']+=1
    out={'方法':c['method'],'参数含义':'量化间隔' if c['method']=='QIM' else '单值修改幅度' if c['method']=='Shehab' else '最低位步长',
         '参数':c['parameters']['strength'],'载体字段':c['field'] or '无可用字段','共同修改上限':config['budget'],
         '前置检查':'通过' if c['status']=='pending_trial' else '排除','无攻击BER':None,'无攻击误码数（含擦除）':None,'无攻击擦除位数':None,
         '置零10%BER':None,'置零50%BER':None,'删除10%BER':None,'删除50%BER':None,
         '原始RMSE':base_rmse,'水印RMSE':None,'RMSE增量':None,'RMSE相对增量%':None,
         '预测输出差RMSE':None,'全表修改记录数':None,'评价集修改记录数':None,'实际最大改变量':None,'酒精含量MSE':None,
         '置零要求后':'未测','置零与用途要求后':'未测','删除要求后':'未测','删除与用途要求后':'未测',
         '用途阈值判定':'未测','依据':'','执行记录':identity or ''}
    if not identity:
        assert c['status']=='blocked'
        out.update({'置零要求后':'前置排除','置零与用途要求后':'前置排除','删除要求后':'前置排除','删除与用途要求后':'前置排除',
                    '依据':'；'.join(ch['reason'] for ch in c['checks'] if ch['status']!='pass')})
        rows.append(out);continue
    execution=store.execution(identity)
    assert execution['status']=='completed'
    message=store.execution_private(identity)['message']
    assert message==config['message'] and store.execution_private(identity)['key']==config['key']
    bits=json.loads(store.artifact(identity,'extracted_bits.json'))['bits']
    clean=ber(message,bits);close(clean,row['clean_ber']);close(clean,execution['metrics']['recovery']['ber'])
    erasures=sum(b is None for b in bits)
    assert erasures==execution['metrics']['recovery']['erasure_bits']
    wh,marked=table(store.artifact(identity,'watermarked.csv'))
    assert h==wh and len(raw)==len(marked)
    deltas=[abs(Decimal(b[col])-Decimal(a[col])) for a,b in zip(raw,marked)]
    assert max(deltas)<=Decimal(str(c['parameters']['strength']))<=Decimal(str(config['budget']))
    assert all(a[j]==b[j] for a,b in zip(raw,marked) for j in range(len(h)) if j!=col)
    measured=next(d for d in execution['metrics']['distortion']['per_column'] if d['field']=='alcohol')
    mse=float(sum(d*d for d in deltas)/Decimal(len(deltas)));close(mse,measured['mse'])
    out.update({'无攻击BER':clean,'无攻击误码数（含擦除）':int(round(clean*len(message))),'无攻击擦除位数':erasures,'全表修改记录数':sum(d!=0 for d in deltas),
                '实际最大改变量':float(max(deltas)),'酒精含量MSE':mse})
    totals['embeddings']+=1
    for cell in row['conditions']:
        label=('置零' if cell['attack']=='zero' else '删除')+str(cell['intensity_percent'])+'%BER'
        attack_row={'方法':c['method'],'参数':c['parameters']['strength'],'攻击':cell['attack'],'强度%':cell['intensity_percent'],
                    'BER':cell['ber'],'状态':cell['status'],'原因':cell['reason'],'攻击记录':cell['record']['id'] if cell['record'] else ''}
        if not cell['record']:
            assert c['method']=='QIM' and cell['attack']=='delete' and cell['status']=='unsupported'
            out[label]='接口不支持';totals['unsupported_attack_cells']+=1;attack_rows.append(attack_row);continue
        r=cell['record'];assert r['status']=='completed'
        bits=json.loads(rs.artifact(r['id'],'extracted_bits.json'))['bits'];close(ber(message,bits),cell['ber'])
        assert r['metrics']['erasure_bits']==sum(b is None for b in bits)
        s=json.loads(rs.artifact(r['id'],'attack_selection.json'))
        key=(cell['attack'],cell['intensity_percent'])
        if key in selections:assert s==selections[key]
        else:selections[key]=s
        ah,attacked=table(rs.artifact(r['id'],'attacked.csv'));assert ah==h
        if cell['attack']=='delete':
            chosen=set(s['deleted']);assert attacked==[r for i,r in enumerate(marked) if i not in chosen]
        else:
            chosen=set(s['zeroed']);expected=[r.copy() for r in marked]
            for i in chosen:expected[i][col]='0'
            assert attacked==expected
        assert len(chosen)==len(raw)*cell['intensity_percent']//100
        out[label]=cell['ber'];totals['attack_conditions']+=1;attack_rows.append(attack_row)
    u=row['utility'];assert u['status']=='completed'
    _,pr=table(us.artifact(u['id'],'predictions.csv'))
    assert [int(r[0]) for r in pr]==te
    assert np.array_equal(np.array([float(r[1]) for r in pr]),y)
    xm=np.asarray([[float(marked[i][j]) for j in fc] for i in te]);pred1=independent_tree_predict(model,xm)
    assert np.allclose(np.array([float(r[2]) for r in pr]),pred0,rtol=1e-12,atol=1e-12)
    assert np.allclose(np.array([float(r[3]) for r in pr]),pred1,rtol=1e-12,atol=1e-12)
    m=u['metrics'];delta=rmse(y,pred1)-base_rmse;output_change=rmse(pred0,pred1)
    close(delta,m['rmse_increase']);close(output_change,m['prediction_delta_rmse'])
    changed=int(np.any(x!=xm,axis=1).sum());assert changed==m['changed_task_input_rows'] and m['carrier_used_by_task']
    out.update({'水印RMSE':rmse(y,pred1),'RMSE增量':delta,'RMSE相对增量%':delta/base_rmse*100,
                '预测输出差RMSE':output_change,'评价集修改记录数':changed,'用途阈值判定':'满足' if delta<=limit else '超限'})
    totals['utility_evaluations']+=1
    for name,scope in report['scopes'].items():
        sr=next(r for r in scope['joint']['rows'] if r['execution_id']==identity)
        protection=next(r for r in scope['protection']['rows'] if r['execution_id']==identity)
        violated=clean!=0 or delta>limit or any(c['ber'] is not None and c['ber']>c['ber_max'] for c in protection['conditions'])
        missing=any(c['ber'] is None for c in protection['conditions'])
        expected='not_met' if violated else 'not_evaluated' if missing else 'met'
        assert sr['status']==expected
        pstatus='无攻击排除' if clean else '攻击超限' if any(c['ber'] is not None and c['ber']>c['ber_max'] for c in protection['conditions']) else '接口不支持' if missing else '保留'
        jstatus='用途超限' if pstatus=='保留' and delta>limit else pstatus
        if name=='zero_10_50':out['置零要求后']=pstatus;out['置零与用途要求后']=jstatus
        if name=='delete_10_50':out['删除要求后']=pstatus;out['删除与用途要求后']=jstatus
    out['依据']='无攻击 BER 不为 0，不能作为可用配置；攻击及用途数值保留供诊断' if clean else '满足置零与用途要求；删除评价接口不支持，不能确认满足删除要求'
    rows.append(out);measurements[(c['method'],c['parameters']['strength'])]=out

assert totals==dict(candidate_rows=11,embeddings=8,attack_conditions=24,utility_evaluations=8,unsupported_attack_cells=8),totals
with store.connect() as db:
    counts={t:db.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0] for t in ('executions','robustness_runs','utility_runs')}
    first_execution=min(datetime.fromisoformat(json.loads(r[0])['created_at']).timestamp() for r in db.execute('SELECT payload FROM executions'))
assert counts=={'executions':8,'robustness_runs':24,'utility_runs':9},counts
assert (OUT/'preregistration.json').stat().st_mtime < first_execution
assert (OUT/'pre_embedding_registration.json').stat().st_mtime < first_execution
registered=json.loads((OUT/'preregistration.json').read_text())
for name,digest in registered['source_hashes'].items():assert sha((ROOT/name).read_bytes())==digest
assert registered['input_sha256']==sha(original)
for a in ('delete','zero'):
    field='deleted' if a=='delete' else 'zeroed'
    assert set(selections[(a,10)][field])<=set(selections[(a,50)][field])

verification=dict(status='artifact_arithmetic_verified',totals=totals,database_record_counts=counts,
    checks=['source values unchanged; historical membership and duplicate groups checked before execution',
            'registered source hashes unchanged; filesystem registration timestamps precede earliest stored execution creation',
            'disjoint fixed training and evaluation rows; saved-model clean predictions independently traversed',
            'constant baseline and paired RMSE/R2/output changes recomputed',
            'all protected fields text-identical; decimal budgets and MSE recomputed',
            'all clean/attack BER including erasures recomputed from saved bits',
            'attacked CSV reconstructed from saved row selections; methods share selections',
            'joint statuses independently recomputed; unsupported never imputed as BER zero',
            '8 unique embedding records; 24 attack records; one model and 8 paired evaluations'],
    scope='No embedding, extraction, attack generation, model fitting or BER repetition. Verifies saved evidence and arithmetic, not an independent reproduction of Shehab algorithm correctness.')
(OUT/'independent_verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
dump_csv('完整选择表.csv',rows);dump_csv('攻击条件明细.csv',attack_rows)

stages=[
 {'要求':'共同字段与预算','待比较配置':11,'可保留':8,'已确认不满足':3,'尚不能确认':0,'依据':'QIM/Shehab 0.4 超预算；LSB 不适用于本连续字段及当前整数约束'},
 {'要求':'再要求无攻击 BER＝0','待比较配置':8,'可保留':4,'已确认不满足':4,'尚不能确认':0,'依据':'Shehab 四组参数均有误码'},
 {'要求':'无攻击＋置零10%/50%','待比较配置':4,'可保留':4,'已确认不满足':0,'尚不能确认':0,'依据':'QIM BER 分别为6.25%/23.4375%，不超过10%/30%上限'},
 {'要求':'再要求 RMSE 相对增量≤1%','待比较配置':4,'可保留':4,'已确认不满足':0,'尚不能确认':0,'依据':'用途要求本轮未进一步减少候选'},
 {'要求':'替代分支：无攻击＋删除10%/50%','待比较配置':4,'可保留':0,'已确认不满足':0,'尚不能确认':4,'依据':'QIM 当前接口不支持删除后的提取；不能写成实测攻击失败'},
 {'要求':'删除分支再加入用途要求','待比较配置':4,'可保留':0,'已确认不满足':0,'尚不能确认':4,'依据':'用途指标通过不能补足缺少的删除保护证据'}]
dump_csv('逐步筛选表.csv',stages)
fields=[{'字段':f['name'],'模型读取':'是' if f['name'] in features else '否','允许嵌入':'是' if f['permission']=='allow' else '否',
         '用途':'目标评分' if f['name']=='quality' else '稳定记录标识' if f['name']=='row_id' else '保护的颜色指示变量' if f['name']=='wine_type_white' else '理化输入',
         '最大改变量':f['max_abs_change'] if f['max_abs_change'] is not None else 0} for f in plan['spec']['fields']]
dump_csv('字段与任务对应.csv',fields)
baseline=[{'模型':'固定 Extra Trees','训练行数':len(tr),'评价行数':len(te),'原始RMSE':base_rmse,'原始MAE':task['metrics']['original']['mae'],
           '原始R2':task['metrics']['original']['r2'],'训练均值预测RMSE':task['metrics']['constant_baseline']['rmse'],
           'RMSE相对参照下降%':report['admission']['rmse_reduction_vs_training_mean']*100,'用途RMSE增量上限':limit}]
dump_csv('任务基线.csv',baseline)
wb=Workbook();wb.remove(wb.active)
for title,data in [('完整选择表',rows),('逐步筛选',stages),('任务基线',baseline),('字段与任务',fields),('攻击条件明细',attack_rows)]:
    ws=wb.create_sheet(title);ws.append(list(data[0]))
    for r in data:
        ws.append([('未执行（前置排除）' if r.get('前置检查')=='排除' else '未测') if v is None else v for v in r.values()])
    ws.freeze_panes='D2' if title=='完整选择表' else 'A2';ws.auto_filter.ref=ws.dimensions
    for c in ws[1]:c.font=Font(name='Microsoft YaHei',bold=True,color='FFFFFF');c.fill=PatternFill('solid',fgColor='24445F')
    for column in ws.columns:
        letter=column[0].column_letter;ws.column_dimensions[letter].width=min(48,max(14,len(str(column[0].value))*2+2))
        for c in list(column)[1:]:
            c.font=Font(name='Microsoft YaHei',size=11);c.alignment=Alignment(vertical='top',wrap_text=True)
            if isinstance(c.value,float):c.number_format='0.000000'
    for i in range(2,ws.max_row+1):ws.row_dimensions[i].height=42
wb.save(OUT/'Wine方法与参数联合比较.xlsx')

fontManager.addfont(str(ROOT/'artifacts/ppt_background/assets/NotoSansSC-Regular.ttf'))
plt.rcParams.update({'font.family':'Noto Sans SC','axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
colors={'QIM':'#315A7D','Shehab':'#666666'}
def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=200,bbox_inches='tight');fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight');plt.close(fig)

params=config['parameters'][:-1];idx=np.arange(len(params))
fig,axes=plt.subplots(1,3,figsize=(13,3.7),sharey=True)
for ax,(field,title,threshold) in zip(axes,[('无攻击BER','无攻击恢复',0),('置零50%BER','50% 记录置零',30),('删除50%BER','50% 记录删除',30)]):
    for method in colors:
        values=[measurements[(method,p)][field] for p in params]
        if all(isinstance(v,float) for v in values):ax.plot(idx,np.array(values)*100,'o-' if method=='QIM' else 's--',color=colors[method],label=method)
        else:ax.text(.05,.12,'QIM：接口不支持',transform=ax.transAxes,color=colors[method])
    ax.axhline(threshold,color='black',lw=.8,ls=':',label=f'BER 上限 {threshold:g}%')
    ax.set_title(title);ax.set_xticks(idx,[str(p) for p in params]);ax.set_ylim(-3,75);ax.set_xlabel('参数值（alcohol 原始单位）');ax.legend(fontsize=9,loc='upper right');ax.grid(axis='y',alpha=.15)
axes[0].set_ylabel('BER（%，含擦除位）');fig.tight_layout();save(fig,'01_参数与保护效果')

fig,axes=plt.subplots(1,2,figsize=(10,3.7))
for method in colors:
    axes[0].plot(idx,[measurements[(method,p)]['RMSE相对增量%'] for p in params],'o-' if method=='QIM' else 's--',color=colors[method],label=method)
    axes[1].plot(idx,[measurements[(method,p)]['预测输出差RMSE'] for p in params],'o-' if method=='QIM' else 's--',color=colors[method],label=method)
axes[0].axhline(1,color='black',lw=.8,ls=':',label='预设上限 1%');axes[0].set_ylabel('任务 RMSE 相对增量（%）');axes[0].set_title('任务性能变化')
axes[1].set_ylabel('原始／水印预测差的 RMSE（评分单位）');axes[1].set_title('预测输出变化（诊断项，不另设阈值）')
for ax in axes:ax.set_xticks(idx,[str(p) for p in params]);ax.set_xlabel('参数值（alcohol 原始单位）');ax.legend(fontsize=9);ax.grid(axis='y',alpha=.15)
fig.tight_layout();save(fig,'02_参数与用途影响')

fig,ax=plt.subplots(figsize=(9,3.6));labels=['字段与预算','无攻击 BER＝0','加入置零要求','再加入用途要求'];counts=[8,4,4,4]
bars=ax.barh(np.arange(4),counts,color='#315A7D',height=.55)
for b,v in zip(bars,counts):ax.text(v+.1,b.get_y()+b.get_height()/2,str(v),va='center')
ax.set_yticks(np.arange(4),labels);ax.invert_yaxis();ax.set_xlim(0,10);ax.set_xlabel('保留的已测配置数量');ax.set_title('置零保护场景：用途要求没有进一步减少候选')
fig.text(.12,.01,'删除保护分支：0 个已确认可用；4 个 QIM 配置因接口不支持而尚不能确认。',fontsize=10)
fig.tight_layout(rect=(0,.06,1,1));save(fig,'03_逐步筛选')

compact=[]
for r in rows:
    if r['无攻击BER'] is None:continue
    compact.append({'方法':r['方法'],'参数':r['参数'],'无攻击BER%':r['无攻击BER']*100,'置零50%BER%':r['置零50%BER']*100,
                    '删除50%BER%':r['删除50%BER']*100 if isinstance(r['删除50%BER'],float) else r['删除50%BER'],
                    'RMSE增量':r['RMSE增量'],'相对增量%':r['RMSE相对增量%'],'预测差RMSE':r['预测输出差RMSE']})

text=f'''# 可靠任务下的方法与参数联合比较：Wine Quality

本轮已完成一组固定条件的联合评价：11组候选，8组执行，24个攻击条件，8次用途评价。原始数值、字段约束、模型输入、数据划分和每个结果均可追溯。**没有得到“两种方法均兼容、再由用途要求筛选”的正向案例，也没有为了得到该结果放宽预算或调整阈值。**

先看[完整工作簿](Wine方法与参数联合比较.xlsx)，或下方结果与图表。此前实现及 Energy、Bike 证据保留在[系统联合评价报告](../console_joint_v5/系统联合评价报告.md)。本轮通过现有后端服务函数执行，未修改线上服务代码，也未将独立实验库冒充用户上传数据的结果。

## 1. 任务、数据与共同条件

采用既有 D08 葡萄酒质量评分回归任务，复用历史训练集2620行与评价集1286行，共3906行。红白葡萄酒作为一个数据集家族，不计为两项独立证据。原有 Ridge 模型没有冒充本轮模型：本轮按系统既定配置训练一次 Extra Trees（100棵树、最大深度12、叶节点最少3条记录、种子20261114），不开展模型搜索。该划分曾用于历史研究，不称为全新独立测试集。

读取官方红白文件的原始数值文本。为接入CSV系统，仅改写文件分隔符、按既有划分重排行、补入受保护记录ID及白葡萄酒指示变量；11个理化字段和质量评分不缩放、不量化、不舍入。历史分组只用于复用样本划分；原始数值与历史原值数组逐项相等，重复预测特征组不跨训练／评价集。

模型读取11个理化字段和颜色指示变量，目标为受保护的`quality`。**所有方法只允许修改模型读取的`alcohol`字段**；其他字段一律禁止修改。具体对应见[字段与任务对应](字段与任务对应.csv)。模型在原始训练集拟合后冻结；评价原始和水印数据在相同1286条评价记录上的推理结果。水印覆盖完整3906行发布表，包括训练部分，但不会用水印数据重新训练模型。

| 条件 | 本轮约定与依据 |
|---|---|
| 共同修改预算 | alcohol原始数值单位下，每值最大改变量0.2；这是事先声明的需求场景，不是仪器精度或实际用户授权容差 |
| 参数 | QIM量化间隔／Shehab单值修改幅度均取0.025、0.05、0.1、0.2；额外登记0.4用于检验预算排除，不执行 |
| 原始消息 | 固定64比特；消息、密钥在预登记中明示；无额外纠错或CRC |
| 无攻击要求 | BER＝0；擦除位计入误码，分母固定为64 |
| 攻击要求 | 记录置零、删除，各10%和50%；对应BER上限10%与30%，沿用v5场景阈值，不宣称存在统一行业标准 |
| 攻击随机性 | 固定种子20261112；相同输入共享攻击位置，各条件均从同一份未攻击水印数据开始 |
| 用途要求 | 相对原始模型，RMSE增量不超过1%；对应绝对增量≤{limit:.9f}个评分单位 |
| 重复次数 | 每个条件一次；没有多消息、多密钥或多随机种子重复 |

参数含义不同：数值相同不表示两种算法执行相同操作，也不意味着实际失真相同。两者接受相同字段许可、最大改变量预算和原始消息量，表中另列实际MSE、最大改变量和修改记录数。

当前比较限定于本地QIM逐值原语和Shehab完整本地复现，不能直接等同于原作者全部实现。QIM提取依赖原始行数与位置；Shehab依赖稳定ID、密钥和嵌入后拟合的阈值。各自依赖在记录中保留，不把提取接口差异写成算法普遍优劣。

## 2. 原始模型是否满足本轮任务要求

{md_table(baseline)}
在运行前登记两项任务准入要求：评价R²至少0.25，且RMSE至少比训练均值预测低10%。本轮R²为{task['metrics']['original']['r2']:.6f}，RMSE下降{report['admission']['rmse_reduction_vs_training_mean']*100:.2f}%，通过本轮准入检查。这支持固定评分回归场景下的用途比较，**不表示模型达到生产部署要求或适合其他葡萄酒来源**。

1%用途阈值先以相对形式登记，原始模型完成后换算为绝对值，在首次嵌入前再次冻结。它用于检验明确偏好下的选择流程，不能解释为葡萄酒领域公认容差。

## 3. 完整结果与逐步筛选

{md_table(compact)}

完整表保留QIM 0.4、Shehab 0.4和LSB的前置排除原因，另列10%攻击、原始／水印RMSE、修改记录数、输出差、MSE和执行记录ID。不支持的删除条件单独标记，未填成BER＝0或BER＝100%。

{md_table(stages)}

![逐步筛选](03_逐步筛选.png)

**方法选择。** 共同字段与预算检查后，有8组待评价配置；要求无攻击BER＝0后，仅剩QIM四组。加入10%和50%置零要求后，这四组仍满足条件；加入用途要求后仍保留四组。若改为删除要求，当前没有已确认可用配置：Shehab在无攻击阶段已排除，QIM是接口不支持。两种原因必须分别报告。

**用途比较。** 八组已执行配置的任务RMSE相对增量均不超过1%，用途要求本轮没有进一步减少候选。不能把该结果写成“用途评价成功区分出最优方案”。Shehab的用途指标即使达标，也不能抵消其无攻击误码。

**参数选择。** Shehab修改幅度从0.025增至0.2，无攻击BER由62.5%降至17.1875%，50%删除BER由64.0625%降至43.75%；同时，RMSE增量从0.000443升至0.004485。已测范围显示恢复有所改善并伴随用途代价增加，但仍没有满足无攻击恢复要求的参数点。不能继续外推更大参数一定可用，更不能在本轮越过0.2预算补测。

Shehab 0.2的无攻击误码共11位，其中10位为投票擦除、1位为明确提取错误，按约定合计11/64＝17.1875%。这属于已有实测BER，不能另列为“没有结果”，也不能排除擦除位后缩小分母。完整表保留误码数与擦除位数。

QIM四个参数的置零BER完全相同：10%置零为6.25%，50%置零为23.4375%。这与本轮零偏移QIM及置零攻击的结构有关，不能据此推断参数对所有攻击均无影响。RMSE增量随参数不单调，当前结果不足以给出唯一最佳参数；应保留四组满足要求的候选及各自实测指标。

![保护结果](01_参数与保护效果.png)

## 4. 用途变化如何解释

![用途结果](02_参数与用途影响.png)

QIM在1286条评价记录中实际修改9—14条；Shehab四组均修改1286条。所有修改都发生在任务读取的同一列，因此较低影响不能归因于嵌入无关字段；但修改范围的算法差异仍须说明。该比较控制的是共同预算上限，并未强制两种方法具有相同实际失真或相同修改数量。

任务RMSE变化较小也不等于每条预测不变。以Shehab 0.2为例，RMSE增量为0.004485，原始与水印预测之间的RMSE为0.091728个评分单位。前者评价相对真实标签的任务性能变化，后者评价输出变化，两者不能互相替代。后者本轮作为诊断项展示，没有临时加阈值筛选。

## 5. 当前能支持哪些结论，还缺什么

- 可以支持：系统按共同字段与预算执行方法／参数比较；恢复检查会排除用途变化较小但无法正确提取消息的配置；改变攻击要求会改变哪些配置能被确认可用；参数增大可以改善部分恢复指标，同时增加用途影响，但并不保证达标。
- 不能支持：本轮两种方法都兼容；用途筛选产生了额外排除；某方法在所有数据或攻击下更好；模型用途已经达到实际部署要求；系统已找到唯一最优参数。
- 仍缺的正向证据：同一可靠任务中至少两种机制不同的方法均通过无攻击检查，然后再比较攻击与用途取舍。本轮没有补上这一点。后续应先核查方法适用范围与实现，再决定是否接入另一个适合既定预算的方法；不能用调整消息、密钥、划分或提高预算反复搜索漂亮结果。
- 本轮未纳入更新、替换和混合攻击，不能声称覆盖全部五类共同攻击。其缺少测量与QIM删除接口不支持是不同状态；范围沿用v5的两个攻击场景，不以扩展攻击替代当前失败的兼容性证据。

## 6. 证据与复核入口

- [完整工作簿](Wine方法与参数联合比较.xlsx)：完整选择表、逐步筛选、任务基线、字段与任务、逐攻击条件。
- [预登记](preregistration.json)与[嵌入前登记](pre_embedding_registration.json)：源文件与代码哈希、输入版本、消息与密钥、参数、模型和阈值。后者明确早于首次执行记录。
- [任务准入](task_admission.json)、[原始结构化结果](wine_results.json)、[独立复核](independent_verification.json)。
- 执行：`apps/watermark-console/.venv-api/bin/python scripts/system/evaluate_console_joint_v6.py`。已有条件只复用，不自动重跑失败或中断记录。
- 图表和复核：`PYTHONPATH=/tmp/datamark-report-v6-deps apps/watermark-console/.venv-api/bin/python scripts/system/report_console_joint_v6.py`。仅读取现有模型、预测、CSV和提取比特，不重新训练、嵌入或攻击。表格导出单独使用openpyxl 3.1.5和et-xmlfile 2.0.0，安装在临时目录，不改动模型运行环境；若临时目录清理，可按`configs/system/requirements-report-v6.txt`重建。
- 数据来源与历史划分：项目内`data/raw/wine_quality_186/`及`data/derived/legacy_uniform_v4/D08/`。实验数据库为`results/system_console_joint_v6/console.sqlite3`，与用户线上数据库分开保存。

独立复核逐项重算BER（含擦除）、预算、字段保持、实际攻击变换、任务误差和筛选判定，并以独立树遍历代码核对保存模型的原始／水印预测。共核验8份水印数据、24个攻击条件、8次用途评价。该复核证明本轮保存产物与表中计算一致，不是对Shehab原论文实现正确性的独立认证。

Material Passport：academic-research-suite授权实验执行与监测；本地数据与固定条件；无统计显著性或总体成功概率推断。中文说明按humanizer-zh校订，保留失败、范围和不确定性。
'''
(OUT/'Wine联合比较报告.md').write_text(text)
manifest=dict(protocol=config['protocol'],report='Wine联合比较报告.md',verification=verification,
    artifacts={p.name:sha(p.read_bytes()) for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='delivery_manifest.json'},
    executables={str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in [Path(__file__),ROOT/'scripts/system/evaluate_console_joint_v6.py']})
(OUT/'delivery_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(verification,ensure_ascii=False,indent=2))
