"""Read-only result analysis: actual compatibility records and reference roadmap.

Does not modify any PPT or run embedding/model/attack experiments.
Run: .venv/bin/python scripts/rp1/stage_results_preview_v2.py
"""
from pathlib import Path
import os, sys, json, hashlib, html
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / 'artifacts/scientific_grid_plot_deps'))
os.environ.setdefault('MPLCONFIGDIR', '/tmp/rp1_stage_preview_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import LogLocator, NullLocator

OUT = ROOT / 'reports/rp1_stage_results_preview_v2'
OUT.mkdir(exist_ok=True, parents=True)
FIG = OUT / 'figures'; FIG.mkdir(exist_ok=True)
BASE = ROOT / 'reports/rp1_conditional_comparison_v3'
SOURCES = {}
for weight in ['Regular', 'Bold']:
    font_manager.fontManager.addfont(ROOT / f'artifacts/ppt_background/assets/NotoSansSC-{weight}.ttf')
plt.rcParams.update({'font.family': 'Noto Sans SC', 'font.size': 12,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'bold', 'pdf.fonttype': 42,
                     'axes.unicode_minus': False})
BLUE = '#2366a8'; ORANGE = '#c56a2d'; TEAL = '#238477'; GRAY = '#64748b'
PAGES = []; CHECKS = {}

def tracked(p):
    p = Path(p)
    if not p.is_absolute(): p = ROOT / p
    SOURCES[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p

def csv(name): return pd.read_csv(tracked(BASE / name))
def js(p): return json.loads(tracked(p).read_text())
def short(x):
    return (x.replace('-numeric-adapted','').replace('-relational-adapted','')
            .replace('-BCH-core-adapted','-BCH').replace('-cluster-adapted','-cluster')
            .replace('-adapted','').replace('Ontology-guided','Ontology'))
def save_data(name, data):
    data.to_csv(OUT / (name + '.csv'), index=False, encoding='utf-8-sig')

def page(section, title, condition, finding):
    fig = plt.figure(figsize=(16,9), facecolor='white')
    fig.text(.045,.956,section,fontsize=13,color=BLUE,weight='bold')
    fig.text(.045,.899,title,fontsize=25,color='black',weight='bold')
    fig.text(.045,.852,condition,fontsize=12,color=GRAY)
    fig.text(.045,.786,finding,fontsize=15,color='black',weight='bold')
    return fig

def table(ax, headers, rows, widths=None, size=12):
    ax.axis('off')
    t = ax.table(cellText=rows,colLabels=headers,cellLoc='left',colLoc='left',
                 bbox=[0,0,1,1],colWidths=widths)
    t.auto_set_font_size(False); t.set_fontsize(size)
    for (r,c),cell in t.get_celld().items():
        cell.set_edgecolor('white'); cell.PAD=.07
        if r==0: cell.set_facecolor('#e6eef7');cell.set_text_props(weight='bold')
        else: cell.set_facecolor('#f4f6f8' if r%2 else 'white')
    return t

def dots(ax, methods, vals, label, log=False, color=BLUE, labels=True):
    y=np.arange(len(methods)); vals=np.asarray(vals)
    ax.scatter(vals,y,s=37,color=color,zorder=3)
    ax.set_yticks(y, [short(m) for m in methods] if labels else ['']*len(y))
    ax.invert_yaxis();ax.set_xlabel(label,fontsize=12)
    ax.tick_params(axis='y',length=0,labelsize=11)
    ax.grid(axis='x',alpha=.16)
    if log:
        if np.all(vals > 0):
            ax.set_xscale('log')
            ax.xaxis.set_major_locator(LogLocator(base=10,numticks=4))
            ax.xaxis.set_minor_locator(NullLocator())
        else:
            ax.set_xscale('symlog',linthresh=1e-7)
            if np.all(vals>=0):
                ax.set_xlim(0,max(vals)*1.6)
                ticks=[0]+[10.**p for p in range(-6,2,2) if 10.**p<=max(vals)*1.6]
                ax.set_xticks(ticks)
    return ax

def finish(fig, name, title, pdf):
    fig.savefig(FIG/(name+'.png'),dpi=150)
    pdf.savefig(fig)
    PAGES.append({'name':name,'title':title})
    plt.close(fig)

compat = csv('experiment1_compatibility_all.csv')
tasks = csv('experiment2_task_all.csv')
purpose = csv('experiment2_purposes_all.csv')
attacks = csv('experiment3_attacks_all.csv')
ranks = csv('task_mean_ranks.csv')
score = pd.read_csv(tracked('reports/rp1_utility_score_v1/panel_rankings.csv'))
reference_ppt=tracked('ppt/研究目标和技术路线/研究目标和内容_创新点及技术路线.pptx')
actual_cfg=js('configs/rp1/minimum_budget_v1/selected_configurations.json')
actual_compare=pd.read_csv(tracked('reports/rp1_minimum_budget_v1/configuration_comparison.csv'))
cfg_index={(r['dataset'],r['method']):r for r in actual_cfg['configurations']}
assert len(cfg_index)==529 and len(actual_compare)==529
assert (actual_compare.selected_BER_max==0).all()
for r in compat[compat.status=='saved_BER_zero'].itertuples():
    rec=js(r.source); c=cfg_index[(r.dataset,r.method)]
    assert rec['input_sha256']==r.input_sha256
    if c['input_sha256'] is not None: assert rec['input_sha256']==c['input_sha256']
    assert rec['message_bits']==r.message_bits
    if c['message_bits'] is not None: assert rec['message_bits']==c['message_bits']
    assert len(rec['checks'])==len(c['configurations'])==3
    assert [v['saved_product'] for v in rec['checks']]==[v['saved_product'] for v in c['configurations']]
presence=pd.read_csv(tracked('reports/rp1_experiment2_systematic_v1/presence_historical_results.csv'))
native=pd.read_csv(tracked('reports/rp1_selection_guide_v2/native_verification_records.csv')).set_index('source_record')
zero=pd.read_csv(tracked('reports/rp1_experiment2_systematic_v1/zero_input_integrity.csv'))
native_rows=[]
for r in presence.itertuples():
    paths=json.loads(r.source_records)
    vals=[]
    for p in paths:
        nr=native.loc[p]
        assert isinstance(nr,pd.Series)
        assert hashlib.sha256(tracked(p).read_bytes()).hexdigest()==nr.source_sha256
        vals.append(bool(nr.saved_positive_accepted))
    assert len(vals)>0 and all(vals)==r.native_accept_all
    native_rows.append(dict(dataset=r.dataset,method=r.method,all_tested_pass=all(vals),
                            evidence=r.source_records,margin_min=r.native_margin_min,margin_max=r.native_margin_max))
native_df=pd.DataFrame(native_rows)
for r in zero.itertuples():
    for p in json.loads(r.source_records): tracked(p)
native_sum=native_df.groupby('method').agg(datasets=('dataset','nunique'),passed=('all_tested_pass','sum')).reset_index()
native_sum['contains_failure']=native_sum.datasets-native_sum.passed
zero['degenerate']=zero.status.str.contains('degenera')
zero['pass_nondegenerate']=(zero.same_accepted_all==True)&~zero.degenerate
zero['contains_failure']=(zero.same_accepted_all!=True)&~zero.degenerate
zero_sum=zero.groupby('method').agg(datasets=('dataset','nunique'),passed=('pass_nondegenerate','sum'),
                                  contains_failure=('contains_failure','sum'),degenerate=('degenerate','sum')).reset_index()
save_data('01b_native_actual_results',native_df)
save_data('01b_zero_actual_results',zero)
save_data('01b_native_summary',native_sum);save_data('01b_zero_summary',zero_sum)
actual_matrix=compat.copy()
actual_matrix['actual_status']=actual_matrix.status
actual_matrix['actual_evidence']=actual_matrix.source
actual_matrix['evaluation_basis']='saved_payload_BER'
for r in native_df.itertuples():
    ix=(actual_matrix.dataset==r.dataset)&(actual_matrix.method==r.method)
    assert ix.sum()==1
    actual_matrix.loc[ix,'actual_status']='native_all_tested_pass' if r.all_tested_pass else 'native_contains_failure'
    actual_matrix.loc[ix,'actual_evidence']=r.evidence
    actual_matrix.loc[ix,'evaluation_basis']='native_decision_on_existing_configurations'
for r in zero.itertuples():
    ix=(actual_matrix.dataset==r.dataset)&(actual_matrix.method==r.method)
    assert ix.sum()==1
    actual_matrix.loc[ix,'actual_status']=('encoding_degenerate' if r.degenerate else
        'zero_all_tested_pass' if r.pass_nondegenerate else 'zero_contains_failure')
    actual_matrix.loc[ix,'actual_evidence']=r.source_records
    actual_matrix.loc[ix,'evaluation_basis']='same_input_verification_and_encoding_condition'
assert len(actual_matrix)==880 and actual_matrix.method.nunique()==40
assert not actual_matrix.actual_status.eq('BER_not_applicable').any()
save_data('01_all_methods_actual_compatibility',actual_matrix)
cost=csv('experiment1_cost_all.csv')
pdf_path=OUT/'阶段性成果_结果预览_v2.pdf'

with PdfPages(pdf_path) as pdf:
    # 1: All message methods, while native verification is explicitly separate.
    msg=compat[compat.status.isin(['saved_BER_zero','input_incompatible'])]
    coverage=msg.groupby('method').status.agg(
        success=lambda s:int((s=='saved_BER_zero').sum()),
        incompatible=lambda s:int((s=='input_incompatible').sum())).reset_index()
    assert len(coverage)==29 and coverage.success.sum()==529 and coverage.incompatible.sum()==109
    save_data('01_message_compatibility',coverage)
    save_data('01_full_compatibility',compat)
    fig=page('研究内容一 · 水印兼容性','29种消息方法：529个组合已实现保存后 BER＝0',
             '22个数据集；每个组合使用已验证配置，消息长度与参数按组合登记。',
             '109个组合缺少方法要求的输入条件；兼容性表不代表统一参数下的成功率。')
    for k,sub in enumerate([coverage.iloc[:15],coverage.iloc[15:]]):
        table(fig.add_axes([.045+k*.475,.18,.435,.55]),['方法','成功数据集','不兼容数据集'],
              [[short(r.method),r.success,r.incompatible] for r in sub.itertuples()],
              [.56,.22,.22],12)
    fig.text(.045,.105,'典型输入要求：ST-Mark需要真实空间坐标；RCV需要时间序列及两个不同物理字段。',fontsize=12)
    fig.text(.045,.06,'另外11种原生核验接口（含6种零水印）单独评价，不以BER登记成功；此处不将它们计入529。',fontsize=12,color=GRAY)
    finish(fig,'01_compatibility','兼容性结果',pdf)

    fig=page('研究内容一 · 实际核验结果','补齐另外11种方法：实际核验结果并非全部成功',
             '40种方法＝29种消息恢复方法＋5种原生检测方法＋6种零水印；以下复用各自已测配置。',
             '消息恢复表中的“BER不适用”，不等于这些方法已经核验成功。')
    fig.text(.045,.705,'原生检测方法｜110个方法—数据集组合',fontsize=15,weight='bold')
    table(fig.add_axes([.045,.415,.91,.255]),['方法','已评价数据集','已测配置均核验通过','存在核验失败的数据集'],
          [[short(r.method),int(r.datasets),int(r.passed),int(r.contains_failure)] for r in native_sum.itertuples()],
          [.34,.18,.24,.24],13)
    fig.text(.045,.36,'零水印｜132个方法—数据集组合',fontsize=15,weight='bold')
    table(fig.add_axes([.045,.105,.91,.225]),['方法','核验通过且无编码退化','存在核验失败','编码退化'],
          [[short(r.method),int(r.passed),int(r.contains_failure),int(r.degenerate)] for r in zero_sum.itertuples()],
          [.34,.30,.18,.18],12)
    fig.text(.045,.045,'统计单位是数据集；“均通过”指该数据集已登记配置均通过原生判定。失败与编码退化仅针对本地已测配置。',fontsize=11,color=GRAY)
    finish(fig,'01b_native_verification','其余11种方法的实际核验结果',pdf)

    scale=cost[cost.sample_type=='scale'].copy();save_data('01c_time_scale',scale)
    fig=page('研究内容一 · 实施成本','输入规模改变嵌入时间排序；QIM提取在三档规模均最快',
             'Forest｜64位消息｜512、2048、8192条｜同机器单线程｜固定各方法参数｜中位数与实测范围。',
             '512条：ATBaM嵌入5.63 ms、QIM 34.81 ms；8192条：ATBaM 65.89 ms、QIM 49.66 ms。')
    for j,op in enumerate(['embed','extract']):
        ax=fig.add_axes([.08+j*.48,.23,.38,.47])
        for m,g in scale.groupby('method'):
            g=g.sort_values('input_rows'); v=g[op+'_ms_median']
            ax.errorbar(g.input_rows,v,yerr=[v-g[op+'_ms_min'],g[op+'_ms_max']-v],
                        marker='o',capsize=3,label=short(m),lw=2)
        ax.set_xscale('log',base=2);ax.set_yscale('log')
        ax.set_xticks([512,2048,8192],['512','2048','8192']);ax.set_xlabel('输入记录数')
        ax.set_ylabel(('嵌入' if j==0 else '提取')+'时间 / ms');ax.grid(alpha=.15)
        if j==1:ax.legend(fontsize=10,loc='upper left')
        bad=scale[scale.ber_max>0]
        ax.scatter(bad.input_rows,bad[op+'_ms_median'],marker='x',s=100,c='crimson',zorder=5)
    fig.text(.045,.115,'红色×：DCT在512条时BER＝0.75，容量不足；该点保留为诊断，不参与成功配置的速度排名。',fontsize=12)
    fig.text(.045,.065,'时间仅含核心嵌入／提取；内存、辅助信息及全部29种消息方法的同配置计时，见随附完整成本表。',fontsize=12,color=GRAY)
    save_data('01c_all_costs',cost)
    finish(fig,'01c_time_scale','实施成本与输入规模',pdf)

    # 2: Bind attack and distortion to identical input and configuration records.
    af=attacks[(attacks.input_rows==512)&(attacks.message_bits==64)&
               (attacks.configuration=='selected')&(attacks.attack=='update')&(attacks.level==50)].copy()
    assert len(af)==15 and af.input_sha256.nunique()==1 and (af.decoder_failure_fraction==0).all()
    rows=[]
    for r in af.itertuples():
        rec=js(f'results/rp1_recovery_evaluation_v1/uses/D24/{r.method}/record.json')
        assert rec['input_sha256']==r.input_sha256 and rec['message_bits']==64
        vals=[]
        for c in rec['checks']:
            st=[x for x in c['input_statistics'] if x['comparison']=='watermark']
            assert len(st)==10
            mse=np.average([x['rmse']**2 for x in st],weights=[x['count'] for x in st])
            assert np.isclose(mse,np.mean(np.square(c['distortion']['rmse_by_field'])))
            sd=np.asarray(c['distortion']['training_std'])
            nrmse=np.sqrt(np.mean(np.square(np.array([x['rmse'] for x in st])/sd)))
            assert np.isclose(nrmse,c['distortion']['nrmse'])
            vals.append({'MSE':mse,'RMSE':np.sqrt(mse),
                         'modified_percent':100*c['distortion']['modified_fraction'],
                         'mean_shift':np.mean(np.abs([x['mean_change'] for x in st])/sd),
                         'variance_shift':np.mean(np.abs([x['variance_change'] for x in st])/sd**2)})
        row={'method':r.method,'BER':r.BER_mean,'NRMSE':r.NRMSE,'source':r.source,
             **pd.DataFrame(vals).mean().to_dict()}
        assert np.isclose(np.mean([c['distortion']['nrmse'] for c in rec['checks']]),r.NRMSE)
        rows.append(row)
    forest=pd.DataFrame(rows).sort_values('BER').reset_index(drop=True)
    save_data('02_forest_distortion_robustness',forest)
    fig=page('研究内容一 · 失真与攻击鲁棒性','同一输入下，低失真与低攻击BER并不总是同时出现',
             'Forest｜512条×10个数值字段｜64位消息｜50%供体更新｜本组全部15种方法。',
             'GAHSW的更新BER最低；HGW的MSE更小，但更新BER约为0.504。')
    ax=fig.add_axes([.08,.21,.39,.49])
    cols=[BLUE if m not in ['GAHSW','HGW'] else ORANGE for m in forest.method]
    for i,r in enumerate(forest.itertuples()):
        ax.scatter(r.MSE,r.BER,c=cols[i],s=48)
        ax.annotate(str(i+1),(r.MSE,r.BER),xytext=(5,5),textcoords='offset points',fontsize=10)
    ax.set_xscale('log');ax.set_xlabel('10个数值字段的平均MSE（对数轴）');ax.set_ylabel('更新攻击BER')
    ax.set_ylim(-.025,.58);ax.grid(alpha=.18)
    table(fig.add_axes([.52,.19,.435,.53]),['编号 / 方法','MSE','修改%','BER'],
          [[f'{i+1}  {short(r.method)}',f'{r.MSE:.3g}',f'{r.modified_percent:.2f}',f'{r.BER:.4f}']
           for i,r in enumerate(forest.itertuples())],[.47,.18,.17,.18],11)
    fig.text(.045,.105,'MSE＝全部512×10个数值单元的平方误差均值；修改%＝发生数值变化的单元占比。',fontsize=12)
    fig.text(.045,.06,'各方法保留已验证参数与修改字段；消息量、输入相同，扰动预算并未强行设为相同。',fontsize=12,color=GRAY)
    finish(fig,'02_distortion_robustness','失真与鲁棒性比较',pdf)

    # 3: Existing two parameter points, all five attacks retained.
    s=attacks[(attacks.method=='Shehab')&(attacks.level==50)].copy()
    save_data('03_shehab_parameters',s)
    fig=page('研究内容一 · 参数权衡','Shehab：参数增大改善删除与更新恢复，却加重置零错误',
             'Forest｜8192条｜64位消息｜攻击强度50%｜参数：budget_training_sd_fraction。',
             '参数0.25 → 0.50：删除BER 0.103 → 0.032；置零BER 0.722 → 0.870。')
    ax=fig.add_axes([.08,.23,.43,.47])
    attack_names={'delete':'删除','update':'更新','replace':'替换','zero':'置零','multifaceted':'组合'}
    for a,col in zip(attack_names,[BLUE,TEAL,'#8a6aaa',ORANGE,GRAY]):
        q=s[s.attack==a].sort_values('parameter_value')
        ax.plot(q.parameter_value,q.BER_mean,'o-',label=attack_names[a],color=col,lw=2,ms=7)
    ax.set_xticks([.25,.5]);ax.set_xlim(.22,.53);ax.set_ylim(0,1)
    ax.set_xlabel('参数值');ax.set_ylabel('攻击后BER');ax.legend(ncol=3,fontsize=11)
    ax.grid(alpha=.18)
    q=s.drop_duplicates('configuration').sort_values('parameter_value')
    table(fig.add_axes([.57,.35,.38,.32]),['指标','参数0.25','参数0.50'],
          [['NRMSE',*[f'{v:.5f}' for v in q.NRMSE]],
           ['macro-F1下降 / 百分点',*[f'{v:.4f}' for v in q.clean_task_F1_drop_pp]]],
          [.50,.25,.25],13)
    fig.text(.57,.25,'更强的数值修改带来更大的任务变化。',fontsize=14)
    fig.text(.045,.105,'选择：删除、更新为主时比较较高参数；置零为主时优先保留较低参数。',fontsize=14,weight='bold')
    fig.text(.045,.06,'线段仅连接两个已测参数；NRMSE为按字段标准差归一化的RMSE，不等同于原始MSE。',fontsize=12,color=GRAY)
    finish(fig,'03_parameter_tradeoff','参数与攻击类型的权衡',pdf)

    # 4: Do not average raw means/variances across unlike field units.
    stat=forest.sort_values('NRMSE').copy();save_data('04_forest_statistics',stat)
    fig=page('研究内容二 · 数值与统计量','数值误差、均值变化与方差变化需要分别观察',
             'Forest｜与保护评价相同的512条输入、64位消息、15种配置｜全部指标越小表示变化越小。',
             '本组WATERMILL的均值变化为0，但NRMSE约为0.00119，方差变化也不为0。')
    for j,(col,label) in enumerate([('NRMSE','NRMSE'),('mean_shift','平均标准化均值变化'),('variance_shift','平均标准化方差变化')]):
        ax=fig.add_axes([.16+j*.275,.23,.23,.49])
        dots(ax,stat.method,stat[col],label,log=True,labels=j==0,color=[BLUE,TEAL,ORANGE][j])
    fig.text(.045,.12,'均值变化：各字段 |μ水印−μ原始| / σ训练 的均值；方差变化：各字段 |v水印−v原始| / σ训练² 的均值。',fontsize=12)
    fig.text(.045,.065,'按NRMSE排序，三图方法顺序相同；横轴为对数刻度，均值变化图使用对称对数以保留0值。',fontsize=12,color=GRAY)
    finish(fig,'04_statistics','数值与统计量保持',pdf)

    # 5: Common panels, all methods per panel; raw ranges accompany ranks in CSV.
    ranksub=ranks[ranks.panel.isin(['P01','P02'])].copy();save_data('05_task_rankings',ranksub)
    fig=page('研究内容二 · 机器学习任务','分类与回归分别排序，避免混合不同指标的单位',
             '共同方法组P01：8种方法；P02：7种方法。每个数据集内排序，再计算平均名次。',
             '名次越小越靠前；分类分数相同的方法保留并列，微小差值不解释为明显退化。')
    for i,panel in enumerate(['P01','P02']):
        for j,(metric,title) in enumerate([('macro_f1_drop_pp','分类'),('rmse_relative_increase_percent','回归 / 预测')]):
            q=ranksub[(ranksub.panel==panel)&(ranksub.metric==metric)].sort_values(['mean_rank','method'])
            ax=fig.add_axes([.15+j*.47,.44-i*.285,.31,.21])
            dots(ax,q.method,q.mean_rank,'平均名次' if i else '',color=BLUE if j==0 else TEAL)
            ax.set_title(f'{panel} · {title} · {int(q.datasets.iloc[0])}个数据集',fontsize=13)
            ax.set_xlim(.8,len(q)+.5)
            for n,r in enumerate(q.itertuples()):ax.annotate(f'{r.mean_rank:.2f}',(r.mean_rank,n),xytext=(6,0),textcoords='offset points',va='center',fontsize=10)
    fig.text(.045,.075,'分类按macro-F1下降（百分点）排序；回归按RMSE相对增幅（%）排序。不同组的名次不合并。',fontsize=12,color=GRAY)
    finish(fig,'05_machine_learning','机器学习用途排名',pdf)

    # 6: OISST full largest common group, same rows and message length.
    o=purpose[(purpose.dataset_name=='OISST')&(purpose.group_id=='0dd05dbd8e2b128f')]
    os=o.pivot(index='method',columns='purpose',values='signed_change').sort_values('E2-03').reset_index()
    assert len(os)==12 and o.input_rows.nunique()==1 and o.message_bits.nunique()==1
    save_data('06_oisst_science',o)
    fig=page('研究内容二 · 科学计算','OISST：事件识别与累计量对水印修改的响应不同',
             '同一932行输入、64位消息｜本比较组全部12种方法｜复用当前保存后BER＝0的成品。',
             'HGW的MHW标记不变；Ontology的MHW标记变化约16.862%，DHW差异RMSE约0.959 ℃·周。')
    table(fig.add_axes([.055,.20,.46,.52]),['方法','MHW标记变化 / %','DHW差异 / ℃·周'],
          [[short(r['method']),f"{r['E2-03']:.6f}",f"{r['E2-26']:.6f}"] for _,r in os.iterrows()],
          [.40,.30,.30],12)
    ax=fig.add_axes([.63,.24,.30,.46]);dots(ax,os.method,os['E2-26'],'DHW差异RMSE（℃·周）',log=True,color=TEAL)
    fig.text(.045,.12,'MHW指标＝相同评分位置上事件标记发生变化的比例；DHW指标＝水印前后累计量输出差异的RMSE。',fontsize=12)
    fig.text(.045,.065,'用途建议：保持事件标记与保持累计量需分别比较；图表仅支持当前输入和参数下的结论。',fontsize=12,color=GRAY)
    finish(fig,'06_oisst_science','OISST科学计算结果',pdf)

    # 7: Complete RNA group, explicitly not a claim about all model types.
    rn=tasks[(tasks.dataset_name=='RNA-Seq')&(tasks.group_id=='e8ffc35474ec9cfe')].copy()
    assert len(rn)==12 and (rn.task_change==0).all()
    rn=rn.sort_values(['science_change','method']);save_data('07_rnaseq_model_science',rn)
    fig=page('研究内容二 · 评价遗漏','分类得分相同，Top20表达集合仍可能变化',
             'RNA-Seq｜相同输入、64位消息与固定分类模型｜本比较组全部12种方法。',
             '12种方法的macro-F1均不变；其中3种方法改变了Top20集合。')
    ax=fig.add_axes([.17,.23,.30,.48]);dots(ax,rn.method,rn.task_change,'macro-F1下降 / 百分点')
    ax.set_xlim(-.015,.015);ax.set_xticks([0]);ax.text(.30,.96,'全部为0',transform=ax.transAxes,fontsize=14)
    ax=fig.add_axes([.57,.23,.34,.48]);dots(ax,rn.method,rn.science_change,'Top20集合损失 / %',labels=False,color=ORANGE)
    ax.set_xlim(-.1,2.9)
    for i,r in enumerate(rn.itertuples()):ax.annotate(f'{r.science_change:.3f}',(r.science_change,i),xytext=(7,0),textcoords='offset points',va='center',fontsize=12)
    fig.text(.045,.12,'Top20集合损失＝100 ×（1 − 水印前后Top20集合交集大小 / 20），再对既定评分对象取平均。',fontsize=12)
    fig.text(.045,.065,'选择：只分类时保留并列配置；还需要保持Top20集合时，优先比较集合损失为0的9种配置。',fontsize=12,color=GRAY)
    finish(fig,'07_rnaseq_science','模型评价遗漏的科学用途变化',pdf)

    # 8: Relative utility scores; no invented global ranking or usability threshold.
    sc=score[score.panel.isin(['P01','P02'])].copy();save_data('08_scores_stability',sc)
    fig=page('研究内容二 · 用途得分与排名稳定性','综合得分用于组内比较，部分方法的领先顺序随权重变化',
             '用途综合分＝50%机器学习分＋50%科学计算分；分项按组内损失归一化到0—100。',
             'P01中Li适配方法保持第一；P02中NSHGW与HGW的顺序随用途权重改变。')
    for i,panel in enumerate(['P01','P02']):
        q=sc[sc.panel==panel].sort_values('rank')
        fig.text(.045+i*.475,.715,f'{panel}｜{len(q)}种方法｜{15 if i==0 else 17}个共同数据集',fontsize=15,weight='bold')
        table(fig.add_axes([.045+i*.475,.27,.435,.40]),['方法','ML分','科学分','综合分','权重名次'],
              [[short(r.method),f'{r.ML:.2f}',f'{r.SCI:.2f}',f'{r.combined:.2f}',
                f'{int(r.weight_rank_min)}—{int(r.weight_rank_max)}'] for r in q.itertuples()],
              [.34,.15,.16,.16,.19],11)
    fig.text(.045,.18,'稳定性检查：机器学习 / 科学计算权重取25/75、50/50、75/25；另有逐个移除数据集的结果。',fontsize=12)
    fig.text(.045,.12,'100分只表示当前组内相对最优；不表示输出完全不变，也不表示科学用途已经达标。',fontsize=12)
    fig.text(.045,.065,'用途分之外，仍需联合检查同配置的输入条件、攻击BER、辅助信息和原始指标变化。',fontsize=12,color=GRAY)
    finish(fig,'08_scores','综合得分及稳定性',pdf)

# Gallery and source index are separate from the presentation pages.
links=''.join(f'<a href="#{p["name"]}">{i+1}. {html.escape(p["title"])}</a>' for i,p in enumerate(PAGES))
sections=''.join(f'<section id="{p["name"]}"><img src="figures/{p["name"]}.png" alt="{html.escape(p["title"])}"></section>' for p in PAGES)
(OUT/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>阶段性成果｜结果预览</title>
<style>body{margin:0;background:#e9edf2;font-family:Arial,"Microsoft YaHei",sans-serif}header{padding:22px 5%;background:white}h1{font-size:22px}nav{display:flex;gap:15px;flex-wrap:wrap}a{color:#2366a8}section{margin:24px auto;max-width:1500px;background:white;box-shadow:0 3px 20px #0001}img{width:100%;display:block}details{margin:20px 5%;padding:18px;background:white}li{margin:6px 0}</style>
<header><h1>已取得的阶段性成果 · 结果预览 v2</h1><p>研究内容一：5页　研究内容二：5页　｜　兼容性来自实际实验记录，结构参考指定技术路线，原PPT未修改</p><nav>'''+links+'''</nav><p><a href="阶段性成果_结果预览_v2.pdf">下载PDF</a> · <a href="sources.json">数据来源</a></p></header>'''+sections+'''
<details><summary>数据与比较口径</summary><p>方法显示名省略adapted后缀；适配身份和完整参数以原比较表为准。每个展示组保留全部方法，未把不同输入或消息量混排。NRMSE、均值与方差变化按原记录的训练标准差归一化。PDF为结果预览，并非新实验。</p><ul>'''+''.join(f'<li><a href="{p.name}">{p.name}</a></li>' for p in sorted(OUT.glob('*.csv')))+'''</ul></details></html>''',encoding='utf-8')
(OUT/'sources.json').write_text(json.dumps(SOURCES,ensure_ascii=False,indent=2)+'\n')
(OUT/'verification.json').write_text(json.dumps({
    'pages':len(PAGES),'message_methods':29,'all_methods':40,'datasets':22,'BER_zero_combinations':529,
    'successful_config_records_checked':529,'native_source_hashes_checked':sum(len(json.loads(x)) for x in presence.source_records),
    'native_combinations':len(native_df),'zero_combinations':len(zero),
    'reference_ppt':str(reference_ppt.relative_to(ROOT)),
    'incompatible_combinations':109,'forest_same_input_methods':len(forest),
    'forest_MSE_checked_against_distortion_record':True,'forest_attack_input_identity_checked':True,
    'RNA_same_group_all_12_F1_zero_checked':True,'OISST_full_group_methods':len(os),
    'new_embeddings':0,'new_training':0,'new_attacks':0,'ppt_modified':False},ensure_ascii=False,indent=2)+'\n')
print(pdf_path)
print(OUT/'index.html')
