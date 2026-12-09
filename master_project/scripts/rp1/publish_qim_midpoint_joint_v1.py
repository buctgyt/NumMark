"""Publish verified midpoint evidence into the existing research entry points."""
from pathlib import Path
import csv
import json

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_qim_midpoint_joint_v1'


def main():
    verification=json.loads((OUT/'verification.json').read_text())
    assert verification['status']=='passed'
    with (OUT/'QIM四参数联合结果.csv').open(encoding='utf-8-sig') as f:rr=list(csv.DictReader(f))
    def row(did,s,attack='update',level=90):
        return next(r for r in rr if r['数据集编号']==did and float(r['strength'])==s and r['攻击代码']==attack and int(r['强度百分比'])==level)
    def science(r):
        return next(x['mean'] for x in json.loads(r['科学指标']) if x['metric']=='温度时间差变化RMSE')
    grid=['| 数据集 | strength=1的BER（%） | 2的BER（%） | 5的BER（%） | 10的BER（%） | 本批BER为0的已测参数 |',
          '|---|---:|---:|---:|---:|---|']
    for did in sorted({r['数据集编号'] for r in rr}):
        rs=[row(did,s) for s in (1,2,5,10)]
        valid=[str(s) for s,r in zip((1,2,5,10),rs) if float(r['BER最大百分比'])==0 and int(r['解码异常次数'])==0]
        grid.append('| '+rs[0]['数据集']+' | '+' | '.join(f"{float(r['BER均值百分比']):.4f}" for r in rs)+' | '+('、'.join(valid) or '无')+' |')
    grid='\n'.join(grid)
    era=['| QIM strength | 90%更新BER（%） | 总NRMSE | 预测RMSE相对增长（%） | 温度时间差变化RMSE（K） |',
         '|---|---:|---:|---:|---:|']
    for s in (1,2,5,10):
        r=row('D18',s)
        era.append(f"| {s} | {float(r['BER均值百分比']):.4f} | {float(r['总NRMSE']):.9f} | {float(r['模型变化均值']):.7f} | {science(r):.7f} |")
    era='\n'.join(era)
    scope='本轮复用7个数据集的42份历史水印数据，补齐strength=2、5的350个攻击条件、31,500条攻击观察及42份用途评价。未重新嵌入、训练模型或计算综合排名。OISST已有四点结果直接复用。'
    gain=[]
    for did,s in [('D01',5),('D18',5),('D19',2)]:
        low,high=row(did,s),row(did,10)
        assert float(low['BER最大百分比'])==0
        decrease=100*(1-float(low['总NRMSE'])/float(high['总NRMSE']))
        gain.append(f"{low['数据集']}在strength={s}时已达到本批90%更新后BER为0，总NRMSE为{float(low['总NRMSE']):.9f}，较strength=10低{decrease:.2f}%。")
    # Assert the stated general observations against all 32 parameter configurations.
    for r in rr:
        if r['攻击代码'] in ('update','replace','zero') and int(r['强度百分比'])==50:
            assert float(r['BER最大百分比'])==0
        if r['攻击代码']=='delete':assert float(r['BER均值百分比'])>0
    evidence='[四参数联合结果](../reports/rp1_qim_midpoint_joint_v1/QIM四参数联合结果.csv)、[保护要求下的已测参数](../reports/rp1_qim_midpoint_joint_v1/保护要求下的已测参数.csv)及[核查记录](../reports/rp1_qim_midpoint_joint_v1/verification.json)'
    addition='### QIM中间参数补测结果\n\n'+scope+'\n\n下表为90%更新后的平均BER。BER为0同时核对全部有效观察和最大值，不能推广为总体无误码保证。\n\n'+grid+'\n\n'+'\n\n'.join(gain)+'\n\n这说明两个端点不足以确定代价较低的可用参数。上述数值仅比较总NRMSE，模型和科学用途仍需逐项检查。Wine Quality和RNA-Seq的四个参数在90%更新下均仍有误码；8个数据集的所有四点在50%更新、替换、置零下均为0，删除攻击下则均未完整恢复。\n\n证据：'+evidence+'。\n\n'
    era_section='''### 1. 参数选择：ERA5中，中间参数可减少满足要求的用途代价

四个QIM参数均满足50%更新和置零后的完整恢复要求。加入90%更新要求后，strength=1、2仍有误码，5、10在本批观察中均BER为0。用途指标均比较原始数据与攻击前水印数据，包含必要量化的总影响。

'''+era+'''

总NRMSE按训练标准差归一化；预测模型和科学计算沿用原评分范围。QIM strength为当前编码数值单位下的量化步长，不直接等于温度改变量。

**选择依据：** 若只要求50%更新和置零后BER为0，strength=1在表内三项用途指标上的代价最低。若增加90%更新后BER为0的要求，strength=5是四个已测点中最小的满足参数，而且表内三项用途代价均低于10。因此，原先仅比较1和10时只能保留10，补齐中间点后可以考虑代价更低的5。不能据此声称5是连续范围内的最优参数，也不能推断它能抵抗删除或混合攻击。

![ERA5参数的保护收益与用途代价](/home/gaoyutao/OISSTv2/reports/rp1_qim_midpoint_joint_v1/ERA5_joint_parameter_curves.png)

'''
    # Store the report itself beside the auditable data, without introducing a new docs entry point.
    (OUT/'README.md').write_text('# QIM中间参数的保护与用途联合实验\n\n'+scope+'\n\n'+addition.replace('../reports/rp1_qim_midpoint_joint_v1/','')+era_section+
        '\n全部五类攻击、五档强度和用途指标见[联合结果工作簿](QIM参数保护与用途联合结果.xlsx)。跨方法主分析见[共同保护比较v3](../rp1_common_protection_comparison_v3/共同保护要求下的方法与参数比较.xlsx)。\n\n'
        '科学评分的两组输入调用已核查与历史总影响定义等价，详见[适配核查](../../configs/rp1/qim_midpoint_joint_v1/science_adapter_addendum.json)。HAR和RNA-Seq的科学评分曾因旧三组索引停止，已复用攻击检查点恢复；参数、攻击和科学指标定义均未改变。\n')
    def edit(name,fn):
        p=ROOT/'docs'/name;s=p.read_text()
        backup=OUT/'archive'/name
        if not backup.exists():backup.parent.mkdir(parents=True,exist_ok=True);backup.write_text(s)
        p.write_text(fn(s))
    def stage(s):
        s=s.replace('9个数据集、181个配置输入组','9个数据集、195个配置输入组')
        s=s.replace('同组包含HGW、WATERMILL、SDHSW及QIM的两个参数。下表列出该组全部5个已测配置','同组包含HGW、WATERMILL、SDHSW及QIM的四个参数。下表列出该组全部7个已测配置')
        line='| QIM，strength=10 |'
        insert=''
        for strength in (2,5):
            r=row('D18',strength)
            insert+=f"| QIM，strength={strength} | {float(r['总NRMSE']):.9f} | 0.0000 | 0.0000 | {float(r['BER均值百分比']):.4f} |\n"
        pos=s.index(line);s=s[:pos]+insert+s[pos:]
        s=s.replace('保留SDHSW、QIM strength=1和strength=10。','保留SDHSW和QIM的四个已测参数。')
        s=s.replace('保留QIM的两个参数。','保留QIM的四个参数。')
        s=s.replace('低参数仍有0.3125%的平均BER，保留QIM strength=10。','strength=1、2的平均BER分别为0.3125%、0.0174%，保留strength=5、10。')
        s=s.replace('尚未回答两个QIM参数应如何选','尚未回答QIM的几个候选参数应如何选')
        a=s.index('### 1. 参数选择：ERA5');b=s.index('### 2. 方法选择：RNA-Seq',a)
        s=s[:a]+era_section+s[b:]
        a=s.index('### 3. 跨数据集结果：');b=s.index('### 4. 无合适配置',a)
        s=s[:a]+'### 3. 跨数据集结果：中间参数如何改变选择\n\n'+addition.split('\n',1)[1]+s[b:]
        s=s.replace('ERA5全部5个配置','ERA5全部7个配置')
        s=s.replace('多数系列仅有两个端点，不能据此给出连续最优值或完整变化规律','QIM的8数据集四点系列已补齐；其他方法仍有端点或用途缺项，均不能据此给出连续最优值')
        a=s.index('以下是本轮确定的补测计划，尚未执行。')
        b=s.index('2. **Forest：',a)
        s=s[:a]+'QIM补测已完成，其余事项尚未执行。执行状态统一维护在[剩余工作与实验缺项](RP1_Required_Experiments.md)。\n\n1. **QIM：8数据集四参数联合结果已齐全。** '+scope+' 图表、候选参数及逐条件结果见'+evidence+'。\n'+s[b:]
        s=s.replace('所有新增参数均需重新生成对应水印数据，并与其保护结果一一关联。','后续参数实验应先核查是否已有匹配水印数据；没有时再生成，并与其保护结果一一关联。')
        return s
    edit('RP1_Stage_Results_Report.md',stage)
    def common(s):
        s=s.replace('更新：共同攻击主实验完成后的系统分析（v2）。本轮分析最新的4,005个“配置／输入／攻击／强度”条件，将保护结果与原始数据到水印数据的用途总影响对应。没有新增实验，也没有计算综合排名。',
                    '更新：QIM中间参数补测后的系统分析（v3）。本版分析4,355个“配置／输入／攻击／强度”条件，将保护结果与原始数据到水印数据的用途总影响对应。'+scope)
        s=s.replace('70个消息配置','84个消息配置').replace('共181个配置输入组','共195个配置输入组').replace('1,410、945、1,650','1,760、945、1,650')
        s=s.replace('QIM（strength=1、10）','QIM（strength=1、2、5、10）')
        a=s.index('### 3.1');b=s.index('### 3.2',a)
        old=s[a:b]
        s=s[:a]+addition.replace('### QIM中间参数补测结果','### 3.1 QIM：中间参数可改变满足要求的选择')+s[b:]
        s=s.replace('8个数据集的QIM strength=1与10','8个数据集的QIM strength=1、2、5、10')
        # Keep old S01-S08 evidence and archived originals at their existing paths.
        s=s.replace('../reports/rp1_common_protection_comparison_v2/共同保护要求下的方法与参数比较.xlsx','../reports/rp1_common_protection_comparison_v3/共同保护要求下的方法与参数比较.xlsx')
        s=s.replace('先看前三张阅读表，再通过条件ID查原始记录。','当前工作簿保留全部条件、候选筛选与参数变化表；四参数阅读表另见[QIM联合结果工作簿](../reports/rp1_qim_midpoint_joint_v1/QIM参数保护与用途联合结果.xlsx)。通过条件ID查原始记录。')
        s += '\n本轮新增参数及用途配对核查见'+evidence+'；v2核查仅对应补测前历史结果。\n'
        return s
    edit('RP1_Common_Protection_Comparison.md',common)
    def tasks(s):
        a=s.index('状态：P01正在执行');b=s.index('\n| 编号',a)
        s=s[:a]+'状态：P01已完成，14个中间参数配置的350个攻击条件、31,500条攻击观察和42份用途评价已核查并合并。42份历史水印数据直接复用，没有重复嵌入。P02—P04尚未执行。\n\n本轮结果见[阶段成果报告](RP1_Stage_Results_Report.md)及[四参数联合结果](../reports/rp1_qim_midpoint_joint_v1/QIM参数保护与用途联合结果.xlsx)。\n'+s[b:]
        s=s.replace('输入与凭据核验已通过；复用42份历史水印数据，正在补齐350个攻击条件和配套用途评分。结果未全部完成前不发布最终结论','已完成并核查通过；350个攻击条件、42份用途评分已合并到四参数结果和共同保护比较v3')
        s=s.replace('每个参数重新生成水印数据，用途影响按原始数据到最终水印数据计算。','优先复用已核验的对应参数水印数据，确实缺少时才重新嵌入；用途影响按原始数据到最终水印数据计算。')
        return s
    edit('RP1_Required_Experiments.md',tasks)
    def entry(s):
        s=s.replace('“共同保护要求下的方法与参数比较 v2”','“共同保护要求下的方法与参数比较 v3”')
        s=s.replace('以及已有数据接入和系统运行证据；末尾给出组会讲述顺序','QIM的8数据集四参数联合结果；扩展与系统实现暂不汇报')
        s=s.replace('原始实验数值未变。','历史实验数值保留，本轮补入中间参数的攻击与用途结果。')
        marker='## 现在采用什么结论\n\n'
        s=s.replace(marker,marker+'**QIM参数证据已更新：** '+ ' '.join(gain)+' 四个已测点仍不能确定连续最优参数。先看[四参数联合结果工作簿](../reports/rp1_qim_midpoint_joint_v1/QIM参数保护与用途联合结果.xlsx)，再查[全部条件与用途v3](../reports/rp1_common_protection_comparison_v3/全部条件与用途.csv)。\n\n')
        s=s.replace('[共同保护比较v2工作簿](../reports/rp1_common_protection_comparison_v2/共同保护要求下的方法与参数比较.xlsx)','[共同保护比较v3工作簿](../reports/rp1_common_protection_comparison_v3/共同保护要求下的方法与参数比较.xlsx)')
        s=s.replace('181个配置输入组、4005个攻击条件、333450条攻击观察；先看“方法选择阅读表”“QIM参数选择阅读表”','195个配置输入组、4355个攻击条件、364950条攻击观察；QIM四参数阅读表见上方联合结果工作簿')
        s=s.replace('**版本规则：** 结论用共同保护比较v2；','**版本规则：** 当前条件比较用共同保护比较v3；QIM中间参数用途更新见[完整配置用途CSV](../reports/rp1_qim_midpoint_joint_v1/results_master.csv)，共1334行；')
        s=s.replace('框架、方法与参数选择、扩展能力的完整说明','评价流程、方法选择、用途比较和参数选择的说明')
        s=s.replace('- **有条件补充：**','- **本轮已完成：** QIM其余7数据集strength=2、5的保护与用途联合补测，8数据集四点系列已齐全。\n- **后续设计或补齐：**')
        return s
    edit('README.md',entry)
    def paper(s):
        s=s.replace('更新：共同攻击系统分析v2。','更新：共同攻击系统分析v3及QIM中间参数补测。')
        s=s.replace('本轮没有新增实验或综合排名。',scope)
        marker='## C02'
        a=s.index(marker)
        s=s[:a]+addition+s[a:]
        s=s.replace('验证状态：ANALYZED。本轮重算的是统计汇总与条件比较，没有重跑实验。','验证状态：QIM新增条件和用途核查通过，其余历史证据保留。新增结果见'+evidence+'。历史v2统计核查如下。')
        return s
    edit('RP1_Paper_Ready_Conclusions.md',paper)
    def masterdoc(s):
        marker='## 三类表各负责什么'
        s=s.replace(marker,'本轮补齐QIM中间参数：当前1334行配置用途记录见[更新后CSV](../reports/rp1_qim_midpoint_joint_v1/results_master.csv)，工作簿见[QIM联合结果中的全量配置用途总表](../reports/rp1_qim_midpoint_joint_v1/QIM参数保护与用途联合结果.xlsx)。新增350个攻击条件已并入[共同保护比较v3](../reports/rp1_common_protection_comparison_v3/共同保护要求下的方法与参数比较.xlsx)。历史v2文件保留；其中中间参数“用途未测”的状态已由本轮结果替代。\n\n'+marker)
        return s
    edit('RP1_Protection_Utility_Results_Master.md',masterdoc)
    print(grid)
    print('\n'.join(gain))
    print('Updated six existing documentation entry points; archived prior text.')


if __name__=='__main__':main()
