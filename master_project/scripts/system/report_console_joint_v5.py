#!/usr/bin/env python3
"""Report saved cases. Does not execute experiments or alter measurement records."""
import csv,json,os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/datamark-v5-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/system_maintenance/console_joint_v5';PAPER=ROOT/'papers/dsit2026'
energy=json.loads((OUT/'full_energy/energy_full_results.json').read_text())
ridge=json.loads((OUT/'full_energy/ridge_results.json').read_text())
bike=json.loads((OUT/'bike_results.json').read_text())
small=json.loads((OUT/'energy_results.json').read_text())
change=json.loads((OUT/'full_energy/threshold_change.json').read_text())
verified=json.loads((OUT/'independent_verification.json').read_text())
rows=[]
for name,joint,allconditions,baseline in [('Energy完整表 / Ridge',ridge['scopes']['zero_10_50'],ridge['scopes']['delete_10_50'],True),('Bike前4096行 / Extra Trees',bike['scopes']['zero_10_50']['joint'],bike['scopes']['delete_10_50']['joint'],True),('Energy前4096行 / Extra Trees',small['scopes']['zero_10_50']['joint'],small['scopes']['delete_10_50']['joint'],False)]:
    for r in joint['rows']:
        d=next(x for x in allconditions['rows'] if x['candidate']['id']==r['candidate']['id'] and x['execution_id']==r['execution_id'])
        m=r['utility']['metrics'] if r['utility'] else None
        def cell(row,level):return next((x['ber'] for x in row['conditions'] if x['intensity_percent']==level),None)
        rows.append(dict(case=name,method=r['candidate']['method'],field=r['candidate']['field'],parameter=r['candidate']['parameters'].get('strength'),preflight=r['candidate']['status'],execution_id=r['execution_id'],clean_ber=r['clean_ber'],zero10_ber=cell(r,10),zero50_ber=cell(r,50),delete10_ber=cell(d,10),delete50_ber=cell(d,50),original_rmse=m['original']['rmse'] if m else None,watermarked_rmse=m['watermarked']['rmse'] if m else None,rmse_increase=m['rmse_increase'] if m else None,baseline_qualified=baseline,joint_zero=r['status'],joint_delete=d['status'],reason_zero=r['reason'],reason_delete=d['reason']))
with (OUT/'current_joint_results.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def n(x,d=6):return '—' if x is None else f'{x:.{d}f}'
def pct(x):return '未评价／不支持' if x is None else f'{100*x:.4f}%'
compact='| 方法 | 参数 | 无攻击 BER | 50%置零 BER | 50%删除 BER | RMSE 增量（Wh） |\n|---|---:|---:|---:|---:|---:|\n'
for r in rows:
 if r['case'].startswith('Energy完整') and r['rmse_increase'] is not None:
  compact+=f"| {r['method']} | {r['parameter']} | {pct(r['clean_ber'])} | {pct(r['zero50_ber'])} | {pct(r['delete50_ber'])} | {n(r['rmse_increase'])} |\n"
text=f'''# 系统联合评价与选择结果（控制台 v0.5）

当前入口：[本地控制台](http://127.0.0.1:5188/?v=joint-v5#new/data)。本报告是本轮实现与评价的统一入口；历史 benchmark 结果未并入本轮测量。

## 1. 本轮完成内容

- 新增固定回归任务：登记输入与目标、按行序或时间划分训练／评价集，在原始训练集训练一次，保存模型并回读验证。
- 关联同一份水印数据的保护与用途指标；显示实测值、阈值、保留／排除依据。未测量、接口不支持、模型基线不足和中断均不会自动通过。
- 接入 Shehab 分组统计水印的完整本地复现流程，与 QIM 逐值量化机制不同。保留原有整数 LSB；本次连续载体场景中 LSB 被前置规则排除，不把它计为已测成功方法。
- 新增联合结果表、参数—指标图、固定模型与逐行预测下载，以及联合筛选报告。

模型准备位于“方法选择”或“参数比较”页面下方的“下游用途评价与联合筛选”。先在需求页填写回归任务、受保护目标列、输入列和 RMSE 增量上限，再保存需求。准备模型后选择要用于联合判定的攻击计划，评价当前消息／密钥比较组。不存在模型参数自动搜索，也不自动推断字段允许修改。

## 2. 方法范围和评价条件

| 方法 | 本轮实现 | 参数含义 | 删除攻击 |
|---|---|---|---|
| QIM | 零偏移逐值量化原语 | 量化间隔 q，字段原始单位 | 当前接口不支持，不伪造 BER |
| LSB | 整数最低位替换原语 | 固定 1 个整数刻度 | 当前接口不支持 |
| Shehab | 本地 v0.8.3 分组、约束优化、拟合阈值与提取 | 单值修改幅度，字段原始单位 | 稳定标识保持时可执行 |

Shehab 采用固定模式搜索设置，最多 60 轮；消息同时包含 0 和 1，分组数 max(128,消息位数)，每组至少 10 行。辅助信息包括阈值和分组设置。稳定标识编码、求解器设置和 CSV 数值边界处理属于本地复现选择，不能称为作者原版或原论文所有细节的精确复现。方法来源见[原论文记录](https://docs.lib.purdue.edu/ccpubs/175/)。

| 场景 | 输入范围 | 允许修改字段／预算 | 任务与划分 |
|---|---|---|---|
| Energy 子集 | 上传文件前4096行 | T1，1 ℃ | 预测 Appliances；前2867行训练、后1229行评价 |
| Bike 子集 | 本地 hour.csv 前4096行 | temp，0.05（数据集归一化温度单位） | 预测 cnt；前2867行训练、后1229行评价；排除 casual、registered 防止目标泄漏 |
| Energy 完整表 | 上传文件全部19735行 | T1，1 ℃ | 预测 Appliances；前13814行训练、后5921行评价 |

上述限制是明确登记的系统评价场景，不代表从数据内容自动推断的数据所有者偏好。全表与子集分别保留原始顺序；只截取记录，不对字段数值量化或改写后再评价。序列化变化、原始来源和输入哈希均保存在预登记文件。Energy 字段单位与任务说明参照 [UCI 数据说明](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction)。

消息固定为64位，密钥和攻击种子固定。对每个输入，QIM 与 Shehab 各登记4个参数，其中1个因超过预算被排除；另外登记LSB。所有保留的真实实验条件执行一次，不用多seed估计均值或成功概率。攻击包括10%、50%置零和删除；两种强度的 BER 上限分别为10%和30%。本轮没有供体，不补造更新、替换和混合攻击数据。

前两场景先登记后执行。完整Energy表是对上传文件的后续扩展，沿用模型和水印参数设置；Ridge是观察到Extra Trees基线失败后新增的固定任务。两者属于明确披露的后续验证，不能包装成全部事先确定的验证集结论。

## 3. 模型基线检查

| 数据范围／模型 | 原始 RMSE | 均值基线 RMSE | R² | 能否支持用途筛选 |
|---|---:|---:|---:|---|
| Energy前4096行／Extra Trees | 122.064045 | 110.745003 | -0.222976 | 否，保留失败记录 |
| Bike前4096行／Extra Trees | 64.046759 | 179.945774 | 0.816824 | 通过本次必要基线检查 |
| Energy完整表／Extra Trees | 126.906796 | 91.646165 | -0.920490 | 否，保留失败记录 |
| Energy完整表／Ridge | 87.664482 | 91.646165 | 0.083591 | 通过必要检查，但预测能力有限 |

Energy 的 Extra Trees 不参与可选配置判定。Ridge 的 R²较低，不能据此声称能耗预测具有较高实际效用；这里只报告该固定模型下的敏感性和筛选过程。更换任务不是重新生成水印数据，本轮Ridge复用了5份已保存水印数据及其攻击记录。

## 4. 方法与参数选择结果

完整 Energy 表、固定 Ridge 模型：

{compact}

**保护条件改变可选方法。** 置零10%和50%条件下，QIM三个已测参数的 BER 分别都是6.25%和26.5625%，满足本次10%／30%上限；Shehab两个已测参数在两种强度下均为50%，不能保留。若改为删除10%和50%，Shehab两个已测参数均为BER=0；QIM是接口不支持，不能据此推断算法必然失败。

**用途要求可以排除已满足保护要求的配置。** 删除要求下，Shehab 0.5与1.0通过保护检查，但RMSE分别增加0.423694和1.208606 Wh，均超过预登记的0.1 Wh上限，当前没有确认满足全部要求的配置。

**调整阈值无需重新做实验。** 事后演示将用途上限改为0.5 Wh，保持删除要求不变，系统只保留Shehab 0.5。数据库中嵌入、攻击和用途测量数量没有增加。这是已有证据的条件判定示例，不是新增实验，也不是依据结果证明0.5 Wh适合真实用户。

**增加参数未必增加保护收益。** 完整Energy表上，Shehab从0.5增至1.0，删除BER仍为0，RMSE增量从0.423694升至1.208606 Wh。在本次已测条件下，增大修改幅度没有改善恢复，却增加了用途代价。QIM三个参数的置零BER也相同，任务误差增量并不单调；不能把更大参数自动当作更好保护。

**方法结论不能跨输入直接推广。** Bike三个Shehab参数的无攻击BER分别为56.25%、53.125%和48.4375%，应在无攻击检查阶段排除。QIM三个已测参数满足本次置零要求，RMSE增量分别为-0.000008、-0.022660和0.008846，均未超过0.1个租赁计数单位。负增量只是该评价集上的误差降低，不构成水印能改善预测的普遍证据。

## 5. 正确性和运行开销

独立脚本从保存CSV、提取比特和逐行预测复算BER、字段保持、预算、MSE、RMSE及筛选判定；不调用在线评分函数，也不重新嵌入、攻击或训练。本轮核验 {verified['totals']['embeddings']} 份水印数据、{verified['totals']['attacks']} 个攻击条件和 {verified['totals']['utility']} 次用途评价，另有1个嵌入中断条件。

完整Energy表的QIM三个配置从嵌入到无攻击测量完成的观测耗时为1.936、1.747和1.833秒；Shehab 0.5、1.0分别为60.277和69.010秒。它们包含保存、回读和评分，不能与仅嵌入原语的毫秒时间混为一谈，也不作为方法性能排名。

Energy子集与Bike子集的本次脚本端到端观测耗时分别为36.883和19.581秒。进程峰值RSS分别为185.422和196.918 MiB，后者是同一进程运行至该时刻的高水位，不是Bike任务独占内存。完整Energy验证发生过中断，续跑的157.924秒不记为完整流程时延。单次运行不报告均值、方差或成功概率。

软件验证共88项API测试（原81项及新增7项），另有6项新页面联调检查；TypeScript与生产构建通过。软件fixture和真实数据测量分别保存。

## 6. 缺项与结论边界

- 完整Energy表的Shehab 0.1在嵌入阶段收到终止信号，记录为中断，没有BER或用途结果，未自动重试。
- 本轮实际比较了QIM和Shehab的已测配置。LSB在所选连续载体上被排除；HGW、WATERMILL、存在性检测和零水印尚未接入该执行流程。
- 当前在线下游执行仅支持回归，分类和科学计算仍是待接入项；NRMSE尚未接入，设置该要求时不能判为全部通过。
- 尚无用户操作效率或满意度研究，也没有跨系统性能对照，因此不声称提高用户决策效率或优于现有系统。
- 本地单用户、进程内任务执行；本文不主张多租户安全、生产级调度或算法安全性证明。

## 7. 文件入口

- `current_joint_results.csv`：27组候选的当前对照，含预算排除、LSB不兼容和中断；Energy完整表采用Ridge，下游基线失败案例仍保留。
- `measured_results.csv`：原先登记任务的逐配置测量，不用后续模型结果覆盖原值。
- `energy_results.json`、`bike_results.json`、`full_energy/energy_full_results.json`：原始场景记录。
- `full_energy/ridge_results.json`：补充固定任务结果；`full_energy/threshold_change.json`：只改变阈值的复用验证。
- `preregistration.json`及`full_energy/`中的登记文件：数据哈希、参数、消息、密钥和源码版本。
- `independent_verification.json`、`browser-acceptance.json`：正确性复核与页面检查。
- `joint_selection.png`、`joint_selection.pdf`：Energy完整表保护与用途对照图。
- 论文：[中文工作稿](/home/gaoyutao/OISSTv2/papers/dsit2026/manuscript_zh.md)、[英文排版稿](/home/gaoyutao/OISSTv2/papers/dsit2026/manuscript_en.pdf)。
'''
(OUT/'系统联合评价报告.md').write_text(text)
# Export an uncluttered scientific figure, real values only.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
fig,axes=plt.subplots(1,2,figsize=(7.2,2.8))
er=[r for r in rows if r['case'].startswith('Energy完整') and r['rmse_increase'] is not None]
for ax,attack,title in zip(axes,['zero50_ber','delete50_ber'],['50% record zeroing','50% record deletion']):
 for method,color,marker in [('QIM','#166b65','o'),('Shehab','#333333','s')]:
  values=[r for r in er if r['method']==method and r[attack] is not None]
  ax.scatter([r['rmse_increase'] for r in values],[r[attack]*100 for r in values],color=color,marker=marker,label=method,s=28)
  for i,r in enumerate(values):ax.annotate(str(r['parameter']),(r['rmse_increase'],r[attack]*100),xytext=(5,6+i*8),textcoords='offset points',fontsize=8)
 ax.axhline(30,color='#777',linestyle='--',linewidth=.8,label='BER limit')
 ax.axvline(.1,color='#999',linestyle=':',linewidth=.8,label='RMSE limit')
 ax.set_title(title);ax.set_xlabel('RMSE increase (Wh)');ax.set_ylim(-3,65);ax.set_xlim(-.05,1.35);ax.grid(alpha=.12);ax.set_ylabel('BER (%)')
 if attack=='delete50_ber':ax.text(.05,48,'QIM: deletion interface unsupported',fontsize=8)
axes[0].legend(fontsize=7,loc='lower right');fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(OUT/f'joint_selection.{ext}',dpi=220,bbox_inches='tight')
fig.savefig(PAPER/'figures/joint_selection.pdf',bbox_inches='tight');plt.close(fig)
# Actual results section, kept separate from design and implementation.
section=f'''## V. 系统评价与结果

### A. 评价设置

评价采用上传的 Appliances Energy Prediction 数据及本地 Bike Sharing 小时数据[6,7]。先使用两份数据各自前4096行，再扩展至Energy全部19735行；保留原有行序、字段值及未修改字段。Energy只允许修改T1，单值预算1 ℃；Bike只允许修改temp，预算0.05个数据集归一化温度单位。消息固定为64位，各方法共享消息、密钥、字段约束和攻击选择位置。每个实验条件执行一次，擦除计入BER，不采用消息完整恢复率。

QIM与Shehab各登记4个参数点，其中最大点超过预算，保留排除记录。Energy参数为0.1、0.5、1、2；Bike为0.005、0.02、0.05、0.1。LSB因连续载体和整数要求不符被排除，不计为已测成功方法。置零与删除分别评价10%和50%强度；BER上限为10%和30%。用途要求为RMSE增量不超过0.1个目标单位。这些阈值用于系统场景验证，不是领域统一标准。

回归模型采用原始前70%记录训练、后30%记录评价。Extra Trees固定100棵树、最大深度12、叶节点最少3条记录和种子20261114。完整Energy表在Extra Trees基线检查失败后，补充固定Ridge模型（α=1），未重新嵌入或攻击。模型变更及完整表扩展均作为后续验证披露，不将其表述为全部预先确定的验证结论。Bike目标cnt的输入排除casual与registered，避免直接泄漏计数目标。

### B. 保护要求与方法选择

表1给出完整Energy表的已完成配置，任务模型为固定Ridge。相同的10%和50%置零要求下，QIM三个参数的BER分别为6.25%和26.5625%，均满足本次阈值；Shehab两组均为50%，应排除。改为删除要求后，Shehab两组在10%和50%删除下均为BER=0；QIM当前接口不支持，不能把缺失值写为失败BER。

表1　完整Energy表的保护与用途结果

{compact}

结果说明系统能够按攻击要求改变当前可选配置集合；它不能证明某方法在所有攻击上占优。Bike的Shehab三个参数在无攻击下BER已为56.25%、53.125%、48.4375%，进一步说明Energy上的可用参数不能直接推广到另一输入。

### C. 用途筛选与参数选择

完整Energy表的Shehab 0.5与1.0均满足删除要求，但固定Ridge的RMSE分别增加0.423694和1.208606 Wh，超过0.1 Wh上限，系统因此不确认任何配置满足全部要求。事后将用途上限改为0.5 Wh，仅Shehab 0.5被保留。该操作没有增加嵌入、攻击或用途测量记录，仅重新判定已有结果；0.5 Wh不是据此推荐给真实用户的通用容差。

同一案例中，将Shehab修改幅度从0.5增至1.0没有改善已测删除BER，却增加了任务误差。QIM三个参数的置零BER相同，RMSE增量分别为0.000224、0.003246和−0.000574 Wh，未呈单调变化。图2展示保护与用途的实测对照，参数未测区间不插值为可行范围。

Bike的QIM三个参数在50%置零下BER均为25%；对应RMSE增量为−0.000008、−0.022660和0.008846个计数单位，均满足0.1上限。负增量仅表示该固定评价集上的误差下降，不作为水印提高模型性能的结论。

### D. 任务基线、正确性和运行开销

Bike原始Extra Trees的RMSE为64.046759，优于均值基线179.945774，R²为0.816824。Energy子集与完整表的Extra Trees分别为122.064045和126.906796，劣于各自均值基线110.745003和91.646165，因此其用途结论被排除。完整Energy表的Ridge RMSE为87.664482，R²为0.083591，只通过必要的基线检查，不能据此主张较高的业务预测效用。

独立核验脚本直接读取保存文件，复算17份水印数据、50个攻击条件和22次用途评价的指标。检查包括禁止修改字段保持、修改预算、原始到水印数据MSE、含擦除BER、逐行预测RMSE及阈值判定。软件验证另覆盖88项API测试与6项新页面联调，不将软件fixture计入真实数据结果。

完整Energy表上，QIM三组从嵌入至无攻击测量完成的单次耗时为1.936、1.747、1.833秒；Shehab 0.5与1.0为60.277、69.010秒。差异反映了本地实现及求解过程，不作为公平算法速度排名。前两个4096行场景的脚本端到端观测为36.883与19.581秒；进程峰值RSS为185.422与196.918 MiB，后者包含该进程此前运行的高水位，不是独占内存。未报告重复运行均值或方差。

### E. 适用范围与限制

完整Energy表的Shehab 0.1在嵌入阶段收到终止信号，没有输出水印数据。系统保留中断记录，未重复该条件；该点不能用于参数结论。续跑时长也不作为完整流程时延。

本次评价仅涉及两个数据来源、有限参数和两类实际攻击。当前在线用途仅实现回归，科学计算和分类仍待接入；存在性检测、零水印及NRMSE未纳入已完成能力。系统采用本地单用户部署，尚无用户研究、跨系统性能对照或多租户验证。因此，本文支持的是已测条件下的可核查选择过程，不是普遍最优方法、用户效率提升或生产部署可靠性结论。

## VI. 结论

本文实现了一个将字段约束、保护要求与固定任务影响关联起来的数值数据水印系统。有限场景表明，候选通过前置检查后仍可能因无攻击恢复、攻击BER或任务误差被排除；参数增大也可能只增加用途代价。系统保留这些排除依据、缺项和中断，并在阈值改变时复用已有测量。后续工作将扩展用途任务和方法接口，并通过明确的用户任务评价操作收益。

'''
p=PAPER/'manuscript_zh.md';s=p.read_text();a=s.index('## V.');b=s.index('## 参考文献');s=s[:a]+section+s[b:]
if '[6]' not in s[s.index('## 参考文献'):]:s+='\n[6] L. Candanedo, Appliances Energy Prediction [Dataset], UCI Machine Learning Repository, 2017. DOI: 10.24432/C5VC8G.\n\n[7] H. Fanaee-T, Bike Sharing [Dataset], UCI Machine Learning Repository, 2013. DOI: 10.24432/C5W894.\n'
p.write_text(s)
print('Reports, CSV, figure and Chinese results updated.')
