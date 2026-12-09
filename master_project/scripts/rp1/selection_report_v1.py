"""Aggregate the small selection study without changing any experiment outcomes."""
from pathlib import Path
from collections import defaultdict,Counter
import sys,json,math
import numpy as np
from scipy.stats import beta
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import selection_study_common_v1 as u

def md(headers,rows):
    return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(str(x) for x in r)+' |\n' for r in rows)

def aggregate():
    profiles=[];observations=[];summaries=[]
    for p in sorted((u.OUT/'forest').glob('*/*/validation/r2/record.json')):
        d=u.read(p);v=d['validation']
        profiles.append(dict(method=d['method'],parameter=d['value'],eligible=d['eligible'],
            parameter_kind='strength' if d['method']=='QIM' else 'gamma',
            positive_score=d['positive']['score'],ber=d['positive']['message_ber'],threshold=v['threshold'],
            wrong_count=v['wrong_count'],wrong_n=v['wrong_n'],wrong_upper95=v['wrong_upper95'],
            field_pass=d['field_pass'],budget_pass=d['budget_pass'],modified_percent=100*d['changed_fraction'],nrmse=d['nrmse'],
            clean_f1=d['task_clean']['macro_f1'],marked_f1=d['task_marked']['macro_f1'],task_loss_pp=d['task_loss_pp'],
            class_changes=d['class_changes'],side_bytes=d['side_bytes'],reused_candidate=d['reused_candidate'],
            source_record=u.rel(p),input_sha256=d['input_sha256'],payload_sha256=d['payload_sha256']))
        attack=u.read(p.parents[2]/'attacks.json');obs=attack['observations'];observations+=obs
        g=defaultdict(list)
        for r in obs:g[(r['attack'],r['level'])].append(r)
        for (a,l),rs in sorted(g.items()):
            n=len(rs);s=sum(x['detected'] for x in rs);loss=[x['task_loss_pp'] for x in rs]
            summaries.append(dict(method=d['method'],parameter=d['value'],baseline_eligible=d['eligible'],attack=a,intensity=l,n=n,
                detections=s,detection_rate=s/n,pointwise_ci95_low=0 if s==0 else beta.ppf(.025,s,n-s+1),pointwise_ci95_high=1 if s==n else beta.ppf(.975,s+1,n-s),
                mean_ber=float(np.mean([x['ber'] for x in rs])),
                clean_accepts=sum(x['clean_accepted'] for x in rs),other_accepts=sum(x['other_accepted'] for x in rs),wrong_accepts=sum(x['wrong_family_accepted'] for x in rs),
                mean_task_loss_pp=float(np.mean(loss)),min_task_loss_pp=min(loss),max_task_loss_pp=max(loss),
                mean_class_changes=float(np.mean([x['class_changes'] for x in rs])),
                reused_attack_scores=sum(x['reused_attack_scores'] for x in rs)))
    assert len(profiles)==6 and len(observations)==4500 and len(summaries)==150
    profiles.sort(key=lambda r:(r['method'],r['parameter']))
    u.csvwrite(u.REPORT/'forest_profiles.csv',profiles);u.csvwrite(u.REPORT/'forest_attack_conditions.csv',observations);u.csvwrite(u.REPORT/'forest_attack_summary.csv',summaries)
    rep=u.rows(u.REPORT/'representative_condition_audit.csv');aligned=u.read(u.OUT/'aligned_hydraulic/validation/r0/record.json')
    comparison=[]
    for m in ('HGW','NSHGW','SCPW','QIM'):
        r=next(x for x in rep if x['dataset']=='D15' and x['method']==m and x['credential']=='0')
        if m=='HGW':
            rr=dict(method=m,source='new_aligned',payload_sha256=aligned['payload_sha256'],detection_pass=aligned['validation']['detection_checks_pass'],
                common_nrmse=aligned['common_nrmse'],modified_percent=100*aligned['changed_fraction'],side_bytes=aligned['side_bytes'],
                clean_f1=float(r['full_primary_before']),marked_f1=aligned['task_metrics']['macro_f1'],
                field_pass=aligned['field_pass'],budget_pass=aligned['budget_pass'],
                input_indices_sha256=aligned['input_indices_sha256'],time_difference_nrmse=aligned['time_difference_nrmse'])
        else:
            rr=dict(method=m,source='reused',payload_sha256=r['payload_sha256'],detection_pass=r['detection_pass']=='True',
                common_nrmse=float(r['common_nrmse']),modified_percent=100*float(r['actual_modified_fraction']),side_bytes=int(r['side_bytes']),
                clean_f1=float(r['full_primary_before']),marked_f1=float(r['full_primary_after']),field_pass=r['field_pass']=='True',budget_pass=r['budget_pass']=='True',
                input_indices_sha256=r['common_indices_sha256'])
            ss=next(x for x in u.rows(u.REPORT/'representative_common_science.csv') if x['dataset']=='D15' and x['method']==m and x['credential']=='0')
            rr['time_difference_nrmse']=float(ss['value'])
        rr['f1_loss_pp']=100*(rr['clean_f1']-rr['marked_f1']);comparison.append(rr)
    assert len({r['payload_sha256'] for r in comparison})==1
    assert len({r['input_indices_sha256'] for r in comparison})==1
    u.csvwrite(u.REPORT/'hydraulic_aligned_comparison.csv',comparison)
    recommendations=[dict(use='Hydraulic fixed classifier macro-F1 preservation',method=r['method'],configuration='aligned64bit/r0',supported=r['detection_pass'] and r['field_pass'] and r['budget_pass'] and r['f1_loss_pp']<=0,evidence=f"F1 drop {r['f1_loss_pp']:.6f}pp; side {r['side_bytes']}B",limit='one credential; native coding and HGW processing cap differ') for r in comparison]
    for r in summaries:
        if r['intensity']==50 and r['attack'] in ('delete','update'):
            recommendations.append(dict(use='CoverType '+r['attack']+' 50%',method=r['method'],configuration=str(r['parameter']),supported='qualified baseline' if r['baseline_eligible'] else 'baseline negative check failed',evidence=f"detection {r['detections']}/30; paired task loss {r['mean_task_loss_pp']:.6f}pp",limit='one512-row input, one credential; neither30/30 nor0/30 is a population guarantee'))
    u.csvwrite(u.REPORT/'conditional_selection.csv',recommendations)
    return profiles,summaries,observations,comparison

def figures(profiles,summaries,comparison):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#0072B2','#D55E00','#009E73'];attacks=['delete','update','replace','zero','multifaceted']
    for field,name,ylabel in [('detection_rate','forest_detection','Detection fraction'),('mean_ber','forest_ber','BER (erasures counted as errors)')]:
        fig,axes=plt.subplots(2,5,figsize=(17,7),sharex=True,sharey=True)
        for i,method in enumerate(['QIM','ATBaM-adapted']):
            params=sorted(p['parameter'] for p in profiles if p['method']==method)
            for j,attack in enumerate(attacks):
                ax=axes[i,j]
                for k,v in enumerate(params):
                    rs=sorted([r for r in summaries if r['method']==method and r['parameter']==v and r['attack']==attack],key=lambda x:x['intensity'])
                    ok=rs[0]['baseline_eligible'];x=[r['intensity'] for r in rs];y=[r[field] for r in rs]
                    label=f"{'strength' if i==0 else 'interval'}={v}"+('' if ok else ' (baseline fail)')
                    ax.plot(x,y,'o-' if ok else 'x--',color=colors[k],label=label,linewidth=1.7,markersize=4)
                    if field=='detection_rate' and ok:ax.fill_between(x,[r['pointwise_ci95_low'] for r in rs],[r['pointwise_ci95_high'] for r in rs],alpha=.09,color=colors[k])
                ax.set_title(method+' / '+attack);ax.set_xticks([10,30,50,70,90]);ax.set_ylim(-.025,1.025);ax.grid(alpha=.2)
                if i==1:ax.set_xlabel('Attacked records (%)')
                if j==0:ax.set_ylabel(ylabel);ax.legend(fontsize=7)
        fig.suptitle('Forest CoverType: fixed 512 rows, 64 information bits, fixed field budgets\n30 paired attack seeds per point; dashed curves fail the unattacked negative check',fontsize=13)
        fig.tight_layout(rect=[0,0,1,.91]);fig.savefig(u.REPORT/(name+'.png'),dpi=180);fig.savefig(u.REPORT/(name+'.pdf'));plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(14,7))
    for i,m in enumerate(['QIM','ATBaM-adapted']):
        ps=sorted([r for r in profiles if r['method']==m],key=lambda r:r['parameter'])
        for ax,field,yl in zip(axes[i],['modified_percent','nrmse','task_loss_pp'],['Modified numeric cells (%)','NRMSE / training SD','Macro-F1 loss (percentage points)']):
            ax.plot([r['parameter'] for r in ps],[r[field] for r in ps],'o-',label=m,color=colors[i]);ax.set_xlabel('QIM strength' if i==0 else 'ATBaM embedding interval');ax.set_xticks([r['parameter'] for r in ps]);ax.set_ylabel(yl);ax.grid(alpha=.2)
        axes[i,2].axhline(0,color='gray',lw=.6)
    fig.suptitle('Unattacked utility: positive loss = worse, negative loss = better; one fixed classifier')
    fig.tight_layout();fig.savefig(u.REPORT/'forest_parameter_utility.png',dpi=180);fig.savefig(u.REPORT/'forest_parameter_utility.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4.5))
    for ax,a in zip(axes,['delete','update','zero']):
        for i,m in enumerate(['QIM','ATBaM-adapted']):
            for r in [r for r in summaries if r['method']==m and r['attack']==a and r['intensity']==50]:
                ax.scatter(r['mean_task_loss_pp'],r['detection_rate'],marker='o' if r['baseline_eligible'] else 'x',color=colors[i],s=60)
                dy=-14 if m=='ATBaM-adapted' and r['parameter']==2 else 7
                ax.annotate(f"{m.replace('-adapted','')}:{r['parameter']}"+('!' if not r['baseline_eligible'] else ''),(r['mean_task_loss_pp'],r['detection_rate']),xytext=(5,dy),textcoords='offset points',fontsize=7)
        ax.margins(x=.22)
        ax.set_title(a+' 50%');ax.set_ylim(-.08,1.15);ax.set_xlabel('Paired macro-F1 loss (percentage points)');ax.set_ylabel('Detection fraction');ax.grid(alpha=.2)
    fig.suptitle('Joint outcomes on the SAME attacks; x / ! = baseline negative check failed')
    fig.tight_layout();fig.savefig(u.REPORT/'forest_joint_tradeoff.png',dpi=180);fig.savefig(u.REPORT/'forest_joint_tradeoff.pdf');plt.close(fig)
    grouped=u.rows(u.REPORT/'grouped_comparisons.csv');fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,m in zip(axes,['NSHGW','WATERMILL']):
        rs=[r for r in grouped if r['method']==m and r['same_reference_input']=='True']
        points=defaultdict(list)
        for r in rs:
            points[(100*float(r['nonmodifiable_field_fraction']),float(r['complete_detection_fraction']))].append(r['dataset'])
        for (x,y),ids in points.items():
            ax.scatter(x,y,color='#0072B2',s=24+8*len(ids))
            label=', '.join(ids) if len(ids)<=3 else f'{len(ids)} datasets'
            dy=(-18 if y>.5 else 22) if 0<x<10 else 5
            ax.annotate(label,(x,y),fontsize=7,xytext=(5,dy),textcoords='offset points')
        ax.set_title(m);ax.set_xlabel('Numeric fields with zero allowed step (%)');ax.set_ylabel('Historical full-check pass fraction (3 credentials)');ax.set_ylim(-.05,1.15);ax.grid(alpha=.2)
    fig.suptitle('Exploratory input-characteristic comparison; historical protocol differences remain')
    fig.tight_layout();fig.savefig(u.REPORT/'feature_detection.png',dpi=180);fig.savefig(u.REPORT/'feature_detection.pdf');plt.close(fig)

def document(profiles,summaries,obs,comparison):
    verification=u.read(u.OUT/'analysis_verification.json');groups=u.rows(u.REPORT/'group_summary.csv');associations=u.rows(u.REPORT/'within_method_associations.csv')
    def line(m,v,a,l):return next(r for r in summaries if r['method']==m and r['parameter']==v and r['attack']==a and r['intensity']==l)
    table=md(['方法','参数','完整检查','误接受/负例','修改比例','NRMSE','无攻击F1下降（百分点）'],[[r['method'],r['parameter'],'通过' if r['eligible'] else '负例检查未通过',f"{r['wrong_count']}/{r['wrong_n']}",f"{r['modified_percent']:.3f}%",f"{r['nrmse']:.6f}",f"{r['task_loss_pp']:+.6f}"] for r in profiles])
    comp=md(['方法','完整检测','修改比例','共同范围NRMSE','辅助文件/B','F1下降/百分点'],[[r['method'],'通过' if r['detection_pass'] else '失败',f"{r['modified_percent']:.4f}%",f"{r['common_nrmse']:.8f}",r['side_bytes'],f"{r['f1_loss_pp']:.6f}"] for r in comparison])
    relevant=[r for r in associations if r['method'] in ('NSHGW','WATERMILL') and r['feature']=='nonmodifiable_field_fraction' and r['outcome']=='complete_detection_fraction']
    asstable=md(['方法','相同参数／负例登记组内数据集数','不可修改字段比例与完整检查通过比例的Spearman相关系数'],[[r['method'],r['datasets'],f"{float(r['spearman_rho']):.3f}"] for r in relevant])
    title='# RP1方法选择研究：输入特征、共同条件与参数权衡\n\n日期：2026-10-31。复用现有22个数据集和40项实现；未新增数据集、方法或训练模型。\n\n'
    body=f'''**本轮得到三项结果。** 全范围比较发现“字段在当前精度与预算下能否修改”与部分方法的检测表现存在明显关联；Hydraulic上对齐HGW的消息内容后，四种代表方法的用途差异仍然存在；Forest CoverType上，增大QIM强度并不能修复删除记录造成的检测失败，ATBaM降低修改密度则伴随消息错误增加。以下结论均限定于已测实现、配置和输入。

## 1. 工作规模与复用

| 内容 | 实际完成 |
|---|---|
| 全范围分组 | 22个数据集、639个有失真方法—数据集组合；零水印132个登记组合另列 |
| 数据特征 | 固定参考输入上计算精度、可修改性、分布、原生时间／空间邻接特征；逐字段明细保留 |
| 代表条件核对 | 4种方法×3个数据集×3组凭据＝36份旧成品；重新计算共同范围的扰动和部分信号指标 |
| 消息条件补齐 | Hydraulic新增HGW：3份校准成品＋1份正式成品；其余3种方法直接复用r0 |
| 参数实验 | Forest CoverType，QIM强度2/5/10、ATBaM间隔1/2/4，共6个正式配置 |
| 参数成品 | 复用8份（6份校准＋2份正式），新增16份（12份校准＋4份正式） |
| 攻击评价 | 4,500个条件；复用1,500组原始攻击检测分数，新算3,000组；所有条件均完成配对任务评价 |
| 全部新增嵌入 | **20份：15份校准＋5份正式**；各指标复用同一成品 |

4,500不是独立数据集数，也不是嵌入次数。每个攻击点含30组随机攻击位置；只使用一个固定输入和一组正式凭据。校准凭据不计为正式重复。部分旧报告链接缺失，本轮读取仍保存的原始记录；未修改历史数据或历史判定。

## 2. 全范围：输入特征怎样与方法表现联系

特征统一从已登记QIM参考输入计算；它只是固定的输入选择规则，不表示QIM是性能基准。各方法仍保留自己的输入范围。**{verification['reference_input_matched']}/639个组合与参考输入的记录和形状相同**；其余组合保留覆盖结果，但不直接参加同输入特征关联分析。

四类特征为：登记量化步长相对训练标准差；字段是否至少允许一个数值步长；确定性最多4096数值行样本上的重复值与偏度；原生轴上的相邻差分。OISST在同一单元年窗口的日轴上计算，ERA5/PDE在同一空间位置的时间轴上计算，不把任意相邻表行解释成时间。

**字段不能修改，不等于整个数据集不能嵌入水印。** Forest CoverType的10个数值字段中，5个在当前1%训练标准差上限与整数步长下的允许修改量为0；其他字段仍可修改。其整数步长是当前输入表示，1%是实验扰动约束，不是用途容差。

{asstable}

上表在同一方法、功能、有效消息量、原生参数以及已登记负例数量／字段定义的分组内计算。它提供了“可修改性可能影响检测”的具体线索，尚未隔离精度、分布和表示协议的影响；同一数据上三组凭据只产生一个数据集级观察。全部{len(associations)}条探索性关联均保存，不按显著性挑选结果，也不将高相关系数解释成因果规律。

![数据特征与检测](feature_detection.png)

图用于查看输入与表现的对应关系，包含同方法的历史配置；重合点标注数据集数量，严格参数／负例分组以[关联明细](within_method_associations.csv)为准。**反例也存在：** CAMELS-US的数值字段均有可修改步长，但NSHGW旧配置仍为0/3完整检查通过；Forest CoverType有一半字段不能修改，QIM旧配置仍为3/3。因此，可修改性只能作为检查输入的一项条件，不能单独决定是否成功。零水印仅登记输入范围、核验结果和退化情况，不加入有失真方法的任务变化排名，见[独立表](zero_watermark_separate.csv)。

## 3. 代表方法：共同条件核对和实际补齐

36份旧成品中，输入记录与形状、64位消息长度和共同评分范围可核对；其中27份的消息内容与相应QIM记录一致，9份HGW使用另一组历史消息。辅助信息、原生编码冗余和HGW的16384数值单元处理上限也不同。

因此，本轮先在Hydraulic将HGW的消息内容和密钥与QIM、NSHGW、SCPW的r0对齐，独立完成3份校准；统一169个周期和原固定分类器。下面四行均使用相同消息内容、相同输入和评分范围：

{comp}

**结果：** 对齐后HGW仍保持分类结果；NSHGW、SCPW也保持，QIM出现分类下降。这说明该具体对照中的差异不能仅用“HGW碰巧用了另一条消息”解释。修改范围、编码、辅助信息仍同时不同，不能进一步断言某一个因素导致全部差异。辅助文件大小未包含可能共享的实现和模型，不能等同于完整系统成本。

OISST和PTB-XL保留全部条件核对及共同范围重算，HGW的旧消息差异明确标出；未宣称这两个数据集已经完成同消息新验证。PTB波形和时间差分按相同的256×1000×12范围评分；用途指标的原单位保留。[36份条件核对](representative_condition_audit.csv)、[共同范围信号结果](representative_common_science.csv)、[已有科学计算明细](representative_science_saved.csv)。

## 4. Forest CoverType：固定预算后的参数结果

所有参数保持512条记录、10个数值字段、64位有效信息、字段预算和固定分类器。QIM只改变原生strength，投影上限一直为10，并受每字段1%训练标准差进一步限制；ATBaM只改变间隔。不同参数的输入与同方法消息完全一致。两种方法间消息位模式和原生编码仍不同，因此优先解释各自的参数曲线。

{table}

F1下降为“对照减水印”，负数表示当前固定模型上的改善。512条记录中有很少的类别样本，原模型也有弱类别；不能把该结果当作方法改善分类的一般证据。

**检测规则变化的说明。** 本轮对所有6档使用相同的负例采样规则，基于3组独立校准凭据的负例最高分确定阈值，然后冻结。即使基准成品复用，也重新校准，攻击原始分数仍可复用。ATBaM间隔1和4各有1/59个负例被接受，对应单侧95%上界约7.79%，未通过原先5%的上界要求；这不等于已证明真实误接受率高于5%，而是当前有限证据不足以满足该规则。未针对该失败重新调阈值。

### 4.1 参数确实改变了嵌入行为

ATBaM间隔从1增至4，修改比例从约4.73%降至1.09%，NRMSE下降；无攻击BER从0增至0.171875。固定分类标签保持，但消息恢复受到影响。QIM强度2/5/10对应的修改比例和NRMSE也确实不同，字段预算始终满足。

![参数与用途](forest_parameter_utility.png)

### 4.2 增大强度未解决QIM的删除敏感性

删除50%记录时，QIM三个强度档均为0/30通过；更新50%记录时三个档均为30/30通过。该对比提示删除与更新不能被视作同一种数值扰动。

实现核查显示，当前QIM按展平数值位置及输入长度重新生成置乱／分组，删除会改变这些对应关系；更新保持行数。该机制与结果一致，**结论限于当前QIM适配实现**，不推广为所有QIM算法都不抗删除，也没有把30/30或0/30解释为总体概率。

### 4.3 ATBaM降低修改密度的代价主要出现在恢复结果

在删除50%条件下，间隔1/2/4的平均BER分别约{line('ATBaM-adapted',1,'delete',50)['mean_ber']:.3f}、{line('ATBaM-adapted',2,'delete',50)['mean_ber']:.3f}、{line('ATBaM-adapted',4,'delete',50)['mean_ber']:.3f}。该趋势与减少嵌入位置后冗余降低一致。间隔1和4未通过未攻击负例检查，因此这些恢复曲线作为诊断保留，不能据此推荐其为合格方案。

ATBaM三档在所有已测攻击配对中均未改变分类标签。这是当前分类器和记录范围的观察，不意味着预测概率、其他用途或其他数据也不变。QIM的配对任务变化有改善也有下降，没有得到“强度越大，分类损失一定越大”的规律。

![攻击后检测](forest_detection.png)

阴影为每个点在固定输入与凭据下的二项95%区间，未作全图同时覆盖保证；虚线标注未攻击负例检查失败。攻击后的正确凭据检测与错误接受分开报告，不因攻击后检测通过就忽略负例。[攻击后负例与任务明细](forest_attack_summary.csv)。

![攻击后BER](forest_ber.png)

BER以64个消息位计，擦除计为错误；与阈值检测分别解释，完整恢复不是本轮检测通过门槛。折线只连接实测强度，不作平滑或强制单调。

![联合权衡](forest_joint_tradeoff.png)

任务差值来自同一攻击作用后的无水印／水印输入；删除和替换使用实际剩余／替换记录及对应标签。所有4500个条件都计算任务，未用单一攻击种子代替30次配对。

## 5. 当前可以支持的选择依据

1. **需要保持Hydraulic当前固定分类器的结果：** 对齐消息后HGW、NSHGW、SCPW满足当前检测与F1保持要求；QIM不满足严格F1保持要求。前三者辅助信息和修改范围有不同代价。
2. **Forest数据可能遭受记录删除：** 增大当前QIM实现的强度不足以解决主要失败。ATBaM间隔2通过未攻击检查，删除50%下30/30检出，但BER不为0，仍不能声称完整消息稳定恢复。
3. **只考虑当前分类标签与较小修改：** ATBaM稀疏配置保持了标签，但必须同时查看消息错误和负例；不能仅凭任务不变作选择。
4. **面向新数据：** 先检查字段在表示精度与预算下是否存在可修改步长，再检查方法的分组和映射条件。现有相关性帮助定位检查项，尚不能构成自动推荐模型。

[统一条件选择表](conditional_selection.csv)同时保留不满足条件的配置。本轮没有给出全局最佳方法，也没有人为设定统一科学可用性阈值。

## 6. 必要的后续边界

若要推广第二项，可优先把OISST或PTB-XL的HGW消息对齐；若要推广第三项，再选择另一组独立记录或凭据确认关键差异。两者均应围绕上述具体结论安排，不必重跑全部方法。Appliances旧表示越界继续单列；统计量旧明细仍缺失，本轮没有据此推断统计量保持与用途保持的关联。

## 7. 数据、代码和复核

- [数据特征表](dataset_features.csv)、[逐字段特征](field_features.csv)、[639项分组结果](grouped_comparisons.csv)、[分组汇总](group_summary.csv)。
- [Hydraulic对齐结果](hydraulic_aligned_comparison.csv)、[6档参数主表](forest_profiles.csv)、[4500条配对攻击结果](forest_attack_conditions.csv)。
- [执行与复核记录](../../results/rp1_selection_study_v1/verification.json)；[Forest冻结协议](../../configs/rp1/selection_study_v1/forest_protocol.json)；[Hydraulic协议](../../configs/rp1/selection_study_v1/aligned_protocol.json)。
- 复算脚本：`scripts/rp1/selection_analysis_v1.py`、`selection_aligned_v1.py`、`selection_forest_v1.py`和`selection_report_v1.py`。执行说明见同目录README。
'''
    (u.REPORT/'report.md').write_text(title+body)

def main():
    profiles,summaries,obs,comparison=aggregate();figures(profiles,summaries,comparison);document(profiles,summaries,obs,comparison)
    u.write(u.OUT/'counts.json',dict(datasets=22,primary_combinations=639,representative_audited_artifacts=36,aligned_comparisons=4,
        new_embeddings=20,new_calibration_embeddings=15,new_validation_embeddings=5,reused_forest_candidates=8,
        attack_conditions=len(obs),reused_attack_scores=sum(r['reused_attack_scores'] for r in obs),new_attack_conditions=sum(not r['reused_attack_scores'] for r in obs),paired_task_evaluations=len(obs),
        forest_qualified_profiles=sum(r['eligible'] for r in profiles),forest_failed_profiles=sum(not r['eligible'] for r in profiles)))
    print('REPORT',u.REPORT/'report.md')

if __name__=='__main__':main()
