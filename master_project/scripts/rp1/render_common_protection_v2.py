"""Render evidence-linked decision summaries from the complete v2 analysis."""
from pathlib import Path
import csv
import hashlib
import json
import sys
from collections import defaultdict

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'reports/rp1_common_protection_comparison_v2'


def rd(name):
    return list(csv.DictReader(open(OUT/(name+'.csv'),encoding='utf-8-sig')))


def save(name,rr):
    fields=list(dict.fromkeys(k for r in rr for k in r))
    rr=[{k:r.get(k,'') for k in fields} for r in rr]
    with open(OUT/(name+'.csv'),'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rr)
    return rr


def fmt(x):
    return f'{float(x):.6g}' if x not in ('',None) else '缺项'


def pct(x):
    return f'{float(x)*100:.4f}' if x not in ('',None) else '缺项'


def md(rr,fields=None):
    fields=fields or list(rr[0])
    def esc(v):return str(v).replace('|','／').replace('\n','<br>')
    names={'平均BER百分比':'平均BER（%）','删除50_BER百分比':'50%删除BER（%）','混合50_BER百分比':'50%混合BER（%）','更新90_BER百分比':'90%更新BER（%）','更新50_BER百分比':'50%更新BER（%）','置零50_BER百分比':'50%置零BER（%）','预测RMSE相对增长百分比':'预测RMSE相对增长（%）','温度时间差变化RMSE_K':'温度时间差变化RMSE（K）','MHW成员变化百分比':'MHW成员变化（%）','DHW变化RMSE':'DHW变化RMSE（℃·周）','F1下降百分点':'F1下降（百分点）'}
    return '| '+' | '.join(names.get(f,f) for f in fields)+' |\n|'+'|'.join('---' for _ in fields)+'|\n'+''.join('| '+' | '.join(esc(r.get(k,'')) for k in fields)+' |\n' for r in rr)


def main():
    r=rd('全部条件与用途')
    master={x['config_id']:x for x in csv.DictReader(open(ROOT/'reports/rp1_protection_utility_master_v2/results_master.csv',encoding='utf-8-sig'))}
    def find(did,method,attack='update',level=50,param=None):
        matches=[x for x in r if x['数据集']==did and x['方法']==method and x['攻击代码']==attack and int(x['强度百分比'])==level
                 and (param is None or float(master[x['配置ID']]['parameter_value'])==param)]
        assert len(matches)==1,(did,method,attack,level,param,len(matches))
        return matches[0]
    def science(x,name):return next(s['mean'] for s in json.loads(x['科学指标']) if s['metric']==name)
    def label(x):
        m=master[x['配置ID']]
        return x['方法']+(f"({m['parameter']}={fmt(m['parameter_value'])})" if m['parameter_value'] else '')
    def pass_ber(x,tau):return x['无攻击通过']=='True' and x['解码异常次数']=='0' and float(x['BER均值'])<=tau
    def labels(rr):
        grouped=defaultdict(list)
        for x in rr:grouped[x['方法']].append(x)
        output=[]
        for method,xx in sorted(grouped.items()):
            mm=[master[x['配置ID']] for x in xx]
            if all(m['parameter_value'] for m in mm) and len({m['parameter'] for m in mm})==1:
                output.append(method+'（'+mm[0]['parameter']+'='+ '、'.join(fmt(v) for v in sorted({float(m['parameter_value']) for m in mm}))+'）')
            else:output.append(method)
        return '；'.join(output) or '无已测配置满足'

    dataset_ids=sorted({x['数据集'] for x in r})
    method_view=[]
    for d in dataset_ids:
        q=find(d,'QIM',param=1)
        rr=[x for x in r if x['比较组']==q['比较组'] and x['强度百分比']=='50']
        fields=dict(数据集=q['名称'],输入形状=q['输入形状'],比较组=q['比较组'],
            同组已测方法='、'.join(sorted({x['方法'] for x in rr})))
        for a,tau,title in [('update',0,'更新50%且BER为0'),('zero',0,'置零50%且BER为0'),('update',.05,'更新50%且平均BER至多5%')]:
            fields[title]=labels([x for x in rr if x['攻击代码']==a and pass_ber(x,tau)])
        fields['QIM低强度总NRMSE']=q['输入总NRMSE']
        fields['全部条件ID']=';'.join(x['条件ID'] for x in rr)
        method_view.append(fields)
    save('方法选择阅读表',method_view)

    endpoints=[]
    for d in dataset_ids:
        qq=[x for x in r if x['数据集']==d and x['方法']=='QIM']
        if len({x['配置ID'] for x in qq})<2:continue
        lo,hi=find(d,'QIM',param=1),find(d,'QIM',param=10)
        row=dict(数据集=lo['名称'],配置低=lo['配置ID'],配置高=hi['配置ID'],参数变化='strength: 1 → 10',
            NRMSE_1=float(lo['输入总NRMSE']),NRMSE_10=float(hi['输入总NRMSE']),NRMSE倍数=float(hi['输入总NRMSE'])/float(lo['输入总NRMSE']),
            模型指标=lo['模型指标'],模型损失_1=lo['模型变化均值'],模型损失_10=hi['模型变化均值'],科学指标_1=lo['科学指标'],科学指标_10=hi['科学指标'])
        for attack,level in [('update',50),('zero',50),('delete',50),('multifaceted',50),('update',90),('zero',90)]:
            a,b=find(d,'QIM',attack,level,1),find(d,'QIM',attack,level,10)
            row[f'{attack}{level}_BER_1']=float(a['BER均值']);row[f'{attack}{level}_BER_10']=float(b['BER均值'])
        row['条件ID']=';'.join(x['条件ID'] for x in qq)
        endpoints.append(row)
    save('QIM参数选择阅读表',endpoints)

    claims=[]
    def claim(cid,title,scope,text,rr,limit):
        claims.append(dict(结论编号=cid,结论=title,适用范围=scope,实际结果=text,限制=limit,
            配置ID=';'.join(sorted({x['配置ID'] for x in rr})),条件ID=';'.join(x['条件ID'] for x in rr)))
    q50=[x for x in r if x['方法']=='QIM' and x['数据集']!='D24' and x['强度百分比']=='50' and x['攻击代码'] in ['update','replace','zero']]
    assert all(pass_ber(x,0) for x in q50)
    qforest=find('D24','QIM',param=1)
    claim('S01','QIM在多个输入上满足整记录更新要求，但不能推广为普遍鲁棒','8个非Forest数据集；已测QIM参数；50%更新、替换和置零',
          f'上述条件平均BER和最大BER均为0；Forest strength=1在50%更新下平均BER={pct(qforest["BER均值"])}%。',q50+[qforest],
          '各数据集输入规模不同；Forest仅有一个已测QIM参数。删除、混合和随机噪声不能由此推出。')
    qp=[x for x in r if x['方法']=='QIM' and x['数据集']!='D24']
    claim('S02','参数收益取决于攻击类型与强度','8个数据集的QIM strength=1与10',
          'NRMSE均增加（1.8399～8.1850倍）；50%更新、替换、置零BER均保持0；90%更新在5个数据集降低、3个持平；50%删除在6个降低、2个升高。',qp,
          '端点比较不保证中间参数单调；用途指标分别报告。Wine和PTB-XL的模型损失变化构成用途上的取舍。')
    oisst=[x for x in r if x['数据集']=='D04' and x['功能']=='message']
    claim('S03','OISST低强度QIM可满足已测更新要求，继续增大强度没有对应收益','同一932×464×1输入、64位；更新、替换、置零10%～90%',
          'QIM strength=1、2、5、10在上述条件均BER=0；strength=1→10时NRMSE 0.000965762→0.00699471，MHW成员变化0.204598%→1.645207%，DHW变化RMSE 0.0313023→0.0977203 ℃·周。',oisst,
          '50%删除的端点BER仍为48.2465%→44.0625%；不构成删除后完整恢复建议。')
    era=[find('D18',m,a,50,p) for m,p in [('QIM',1),('SDHSW',None)] for a in ['update','zero']]
    claim('S04','ERA5的候选方法随攻击要求改变','同一162×16×8×5输入、64位',
          '50%置零时QIM strength=1与SDHSW均BER=0，SDHSW的NRMSE、模型损失和温度时间差变化RMSE均较低；50%更新时SDHSW BER=3.9583%，QIM为0。',era,
          '只比较已测均值；未检验微小模型差值的统计显著性；不推断50%以上置零仍成立。')
    rna=[find('D21',m,'update',50,p) for m,p in [('QIM',1),('QIM',10),('WATERMILL',None)]]
    claim('S05','RNA-Seq中同样达到恢复要求的配置仍存在用途取舍','同一64×512输入、64位；50%更新',
          '低强度QIM与WATERMILL均BER=0、模型macro-F1不变；WATERMILL NRMSE较低（0.000550326对0.000726251），Top20重合率较低（0.998889对0.999861），表达排序相关较高（0.999299对0.999041）。',rna,
          '科学评分范围沿用原任务；HGW的801×512与SDHSW的792×512/32位不在此组；两方法没有全面优胜关系。')
    pr=[x for x in r if x['功能']=='presence' and x['方法'] in ['AK','B2Mark'] and x['强度百分比']=='50']
    claim('S06','存在性检测可形成条件性候选，但必须同时报告漏检与误报','原有冻结阈值；50%五类攻击',
          'AK在9个数据集每个条件的检出率为95.5556%～100%，错误密钥误报为0～2/90；B2Mark仅RNA-Seq的无攻击3份全部通过，50%更新检出率100%、错误密钥0/90。',pr,
          '95%检出/5%观察误报仅为分析情景；不证明总体误报率≤5%。RNA-Seq存在性方案尚缺本批科学用途评分。')
    zr=[x for x in r if x['功能']=='zero']
    claim('S07','零水印的完整性检测与来源核验必须分别选择','9个数据集的既有注册输入；五类攻击10%～90%',
          'Camara和KhanHusain各13个配置输入组的325个攻击条件均检出全部有效篡改，攻击后错误密钥误报为0；Zhao各条件来源核验接受率仅0～12.2222%。',zr,
          '注册输入及规模不同；不据零失真给出总排名。当前强度不能替代单点或更弱篡改验证。')
    sh=[x for x in r if x['方法']=='Shehab' and x['强度百分比']=='50']
    claim('S08','Shehab增大参数可改善删除恢复，却加重置零错误','Forest 8192×10、64位，五个已测参数0.25～0.5',
          '参数0.25→0.5：NRMSE 0.0740130→0.138696；F1下降0.0218434→0.595577个百分点；50%删除BER 10.2604%→3.1771%，50%置零BER 72.2396%→86.9792%。',sh,
          '仅Forest单数据集证据；0.375为五个已测点中首个满足50%删除平均BER≤5%的值，非连续最优参数。')
    save('结论与证据',claims)

    # Examples chosen after systematic summaries: plateau, conditional dominance,
    # multidimensional tradeoff, reversed trend, and different functional goals.
    case_rows=[]
    for cid,criterion,rr in [
        ('S03','保护收益停滞', [find('D04','QIM',param=p) for p in [1,2,5,10]]),
        ('S04','攻击要求改变候选',era),('S05','用途指标各有取舍',rna),
        ('S02','增大参数反而加重错误',[find('D20','QIM','delete',50,p) for p in [1,10]]),
        ('S06','检出率与数值代价取舍',[find('D21',m) for m in ['AK','B2Mark']])]:
        for x in rr:case_rows.append(dict(结论编号=cid,选例理由=criterion,**{k:x[k] for k in ['条件ID','比较组','配置ID','名称','方法','参数','攻击','强度百分比','BER均值','BER最小','BER最大','检出率','错误密钥误报率','输入总NRMSE','模型指标','模型变化均值','科学指标']}))
    save('代表案例',case_rows)

    meth_table=[{k:x[k] for k in ['数据集','输入形状','更新50%且BER为0','置零50%且BER为0','更新50%且平均BER至多5%']} for x in method_view]
    param_table=[dict(数据集=x['数据集'],NRMSE倍数=fmt(x['NRMSE倍数']),删除50_BER百分比=pct(x['delete50_BER_1'])+' → '+pct(x['delete50_BER_10']),
        混合50_BER百分比=pct(x['multifaceted50_BER_1'])+' → '+pct(x['multifaceted50_BER_10']),更新90_BER百分比=pct(x['update90_BER_1'])+' → '+pct(x['update90_BER_10'])) for x in endpoints]
    era_table=[dict(方法=label(x),攻击=x['攻击']+'50%',平均BER百分比=pct(x['BER均值']),总NRMSE=fmt(x['输入总NRMSE']),预测RMSE相对增长百分比=fmt(x['模型变化均值']),温度时间差变化RMSE_K=fmt(science(x,'温度时间差变化RMSE'))) for x in era]
    rna_table=[dict(方法=label(x),平均BER百分比=pct(x['BER均值']),总NRMSE=fmt(x['输入总NRMSE']),F1下降百分点=fmt(x['模型变化均值']),Top20平均重合率=fmt(science(x,'Top20平均重合率')),表达排序相关=fmt(science(x,'表达排序相关'))) for x in rna]
    oisst_table=[dict(strength=p,总NRMSE=fmt(find('D04','QIM',param=p)['输入总NRMSE']),MHW成员变化百分比=pct(science(find('D04','QIM',param=p),'MHW成员改变比例')),
        DHW变化RMSE=fmt(science(find('D04','QIM',param=p),'DHW变化RMSE')),更新50_BER百分比=pct(find('D04','QIM',param=p)['BER均值']),删除50_BER百分比=pct(find('D04','QIM','delete',50,p)['BER均值']),混合50_BER百分比=pct(find('D04','QIM','multifaceted',50,p)['BER均值'])) for p in [1,2,5,10]]
    shehab_table=[]
    for p in [.25,.3125,.375,.4375,.5]:
        x=find('D24','Shehab','delete',50,p)
        shehab_table.append(dict(参数=p,总NRMSE=fmt(x['输入总NRMSE']),F1下降百分点=fmt(x['模型变化均值']),删除50_BER百分比=pct(x['BER均值']),更新50_BER百分比=pct(find('D24','Shehab',param=p)['BER均值']),置零50_BER百分比=pct(find('D24','Shehab','zero',50,p)['BER均值'])))
    readme='''# 共同保护要求下的方法与参数比较：阅读说明

先看“方法选择阅读表”“QIM参数选择阅读表”“结论与证据”，再按条件ID查明细。“代表案例”在全量分析后选取，不代替系统结果。

- 文档：[共同保护要求比较](../../docs/RP1_Common_Protection_Comparison.md)、[论文结论](../../docs/RP1_Paper_Ready_Conclusions.md)。
- BER在CSV与Excel中为0～1比例，文档带“百分比/%”的列乘100显示。NRMSE无量纲；模型与科学指标保留各自单位。
- 方法选择阅读表只展示每个数据集的QIM低强度所在输入组、50%攻击。所有输入组、五种攻击、五档强度和四个BER上限均保留在明细中。
- “满足要求”是本批观察的条件筛选，不是总体可靠性保证；未被其他配置全面降低用途代价也不等于全部用途可用。
- 两种检测筛选情景均为描述性分析：全部检出且未观察到误报；检出率至少95%且观察误报率至多5%。原方法阈值未改变；无攻击与攻击后负例分开保留。
- 零水印以实际输入哈希及ID分组。Wine与CAMELS部分三份证书输入不同，每组只有一份、每条件30次，不能合称同一输入三次重复。
- `source_manifest.json`记录数据来源；`analysis_checks.json`记录分析范围；`verification.json`记录独立交叉核查结果。
- 本目录为新分析层，不覆写原始实验结果。历史文档快照在`archive/`，旧目录中的统计仍对应其原批次。
'''
    (OUT/'README.md').write_text(readme,encoding='utf-8')
    archive=OUT/'archive';archive.mkdir(exist_ok=True)
    for name in ['RP1_Common_Protection_Comparison.md','RP1_Paper_Ready_Conclusions.md']:
        old=ROOT/'docs'/name
        dest=archive/name
        if not dest.exists():dest.write_bytes(old.read_bytes())

    report=f'''# 共同保护要求下的方法与参数比较

更新：共同攻击主实验完成后的系统分析（v2）。本轮分析最新的4,005个“配置／输入／攻击／强度”条件，将保护结果与原始数据到水印数据的用途总影响对应。没有新增实验，也没有计算综合排名。

**主要结果：方法选择会随攻击要求改变；增大参数在部分强攻击条件下有收益，但在其他条件下会停滞或恶化。** 目前可以给出已测输入与参数下的选择依据；尚不能给出适用于所有数值数据的最优方法或连续最优参数。

完整工作表：[共同保护要求下的方法与参数比较.xlsx](../reports/rp1_common_protection_comparison_v2/共同保护要求下的方法与参数比较.xlsx)。先看前三张阅读表，再通过条件ID查原始记录。论文表述见[论文结论](RP1_Paper_Ready_Conclusions.md)。

## 1. 比较范围与规则

本轮覆盖9个数据集，合并最近共同攻击实验与Forest既有主实验：70个消息配置、45个存在性检测配置、66个零水印“配置＋实际输入”组，共181个配置输入组。分别有1,410、945、1,650个攻击条件。原有180次解码异常保留；“已有结果”不等于“保护达标”。全部22个数据集的既有、缺失和不支持清单另附，不要求补齐所有历史参数。

1. **共同条件。** 方法比较要求同一任务、原始输入、形状、消息量及提取端原始数据访问条件。消息型进一步核对导出条件、字段及训练尺度、原始模型评分和评分范围；零水印按实际注册输入及ID分组。必要量化计入总用途影响，不单独研究数据转换。
2. **恢复要求。** 首先要求无攻击三份水印数据均BER=0。攻击后以平均BER及最小／最大值为主，同时检查解码异常和有效次数。主分析使用BER=0；1%、5%、10%上限仅展示容错要求变化，不是通用合格标准。平均BER达标不保证每次攻击都达标；CRC另列，缺项不等于通过。
3. **检测要求。** 存在性检测使用原有阈值下的检出率和错误密钥误报；零水印分别报告篡改检出率、来源核验接受率。主表保留实际数值，另给出两种经验筛选情景，不能解释为总体误报率保证，也不能称为统一ROC-AUC。
4. **用途代价。** 数值失真、模型损失、科学指标分别比较，不加权求总分。只有指标定义、范围齐全且一致，才判断某配置的各项已测代价均不高于另一配置。模型分数的偶然提高不计为收益；原始正负值仍保留。数值容差1e-12仅处理计算误差，不表示统计显著性或应用容差。
5. **重复与证据范围。** 每份既有水印数据／证书、每个攻击条件使用30个攻击种子。常见条件共90次，部分零水印实际输入组仅30次。不能把这些记录当成独立数据集。无攻击负例沿用原记录，数量和构成不同；攻击后负例统一为每份每条件30个错误密钥，两者分开报告，不作相同置信度的误报排名。相同攻击在不同方法间共享位置，更新与替换对忽略ID的方法可能给出相同数值输入，不算两份独立验证证据。

表中用途影响均在攻击前计算；不能据此声称攻击后的数据仍适合原用途。方法的修改预算、辅助文件和调参资源未统一，因此结论针对配置，不是算法最优性能比较。

## 2. 方法选择：加入攻击要求后，还能选择哪些方法？

### 2.1 消息恢复：先看同一输入组中的候选

下表取每个数据集QIM strength=1所在的比较组，展示50%攻击下的选择。表内只列满足要求的配置；没有列出的同组配置可能BER超限或不支持。所有其他输入组与10%～90%曲线均保留在工作表，不能把本表当作9个数据集的全部候选。

{md(meth_table)}

这个结果有三个直接含义：

- **QIM可在多个输入上满足更新要求，但Forest构成反例。** 8个非Forest数据集的已测QIM参数，在50%更新、替换和置零下均BER=0。Forest当前512×10、strength=1配置在50%更新下BER为14.8611%，不满足这一要求；Forest没有其他QIM攻击参数点可据此补推。
- **BER=0并不总要求选择QIM。** ERA5在50%置零下，SDHSW与QIM都满足要求；RNA-Seq的64×512输入上，WATERMILL也满足50%更新、替换和置零要求。接着需要比较用途，而非直接宣布一种方法最好。
- **删除要求显著缩小了可选范围。** 9个数据集所有已测QIM参数在删除10%～90%下均未达到BER=0；HGW、SDHSW、WATERMILL当前接口不支持本协议的删除与混合攻击。Forest其他方法仍有证据，例如8192×10输入上的Sardroudi在50%五类攻击下均BER=0；它不能与512×10输入组直接比较用途优劣。

Credit的HGW、SDHSW及CAMELS的HGW因导出条件不同，未进入上表对应QIM组；RNA-Seq的HGW为801×512、SDHSW为792×512且仅32位，也不能直接加入64×512、64位组。分组理由见“可比条件与无攻击审查”。

### 2.2 存在性检测：AK覆盖较广，RNA-Seq还存在B2Mark候选

AK在9个数据集的无攻击三份水印数据均检出；在50%五类攻击下，每个条件检出率为95.5556%～100%，错误密钥误报0～2/90。按“检出率至少95%、本批观察误报率至多5%”筛选，这些条件均满足，但此处不证明总体误报率≤5%。更严格的“全部检出且无观察误报”会排除部分条件，完整范围见工作表。

B2Mark仅RNA-Seq的无攻击三份全部通过；其他数据集未全部通过。PKF、TabularMark、MomentCorr在本轮9个数据集均没有三份全部通过的无攻击配置，暂不能作为当前可靠交付的候选，不据此断言论文算法本身无效。

RNA-Seq同一64×512输入在50%更新下，AK检出率95.5556%，B2Mark为100%，两者错误密钥均0/90；NRMSE分别为0.000265080和0.00344320，模型macro-F1均不变。因而AK数值代价较低，B2Mark在这一条件下漏检更少。本批存在性配置尚无对应科学用途评分，不能进一步给出基因表达集合保持建议。

### 2.3 零水印：按完整性检测与来源核验分别选择

Camara与KhanHusain各覆盖9个数据集、13个实际输入组，每个输入组25个攻击条件。在各自325个条件中，所有有效篡改均被检出，攻击后错误密钥均未被接受。这支持把它们列为本轮10%～90%篡改检测的候选；不同输入规模、注册开销和更弱篡改尚不能据此比较。

反例需要保留：BC在Wine的更新和置零五档攻击下篡改检出率均为0；DCT在OISST的对应十个条件也均为0。DCT在RNA-Seq虽能检出本轮篡改，但无攻击错误密钥27/27被接受，不能仅按篡改检出率推荐。攻击后拒绝也可能只是检测到行数或ID变化，不能据此声称检测到了所有数值篡改。

来源核验方面，Zhao在全部225个攻击条件下接受率为0～12.2222%，当前不支持攻击后继续核验来源的选择建议。CuiXu仅少量条件满足上述95%／5%观察情景：RNA-Seq的32×512输入支持删除10%、30%及其余四类攻击10%；Wine和CAMELS的64行注册输入在部分10%条件下通过，各输入须分开看。其512行配置在Wine、CAMELS无攻击已失败，Credit另有错误密钥误报问题。不能把注册规模和输入同时变化的结果写成单一参数效应。

## 3. 参数选择：增加用途代价，是否换来了保护收益？

共有11组具有至少两个共同攻击参数点的系列：QIM跨8个数据集，另有Forest的Shehab、Sion、SCPW。另有2组只测过一个攻击参数点，不能分析参数变化。分析表保留这13组的全部56个历史参数点，其中13个有无攻击恢复失败，其他点也可能没有共同攻击结果；可比较的相邻攻击参数对有390个条件。不能将已恢复成功的参数点视为全部搜索范围。

### 3.1 QIM：中等攻击下收益停滞，强攻击下可能改善

以下比较strength=1与10。箭头两端均为实际已测值，BER列单位为百分比；NRMSE倍数为strength=10相对于1的比值。

{md(param_table)}

全部8个数据集的NRMSE增加，增幅为1.8399～8.1850倍；有科学评分的6个数据集，其已测科学用途指标也均向更大变化方向移动。与此同时：

- 50%更新、替换和置零下，两个端点的BER均为0，没有新增恢复收益。
- 90%更新下，Credit、Wine、ERA5、CAMELS、RNA-Seq的BER降低；OISST、HAR、PTB-XL仍为0。Credit、ERA5、CAMELS的高强度参数达到BER=0，Wine和RNA-Seq仍有错误。
- 50%删除下6个数据集BER降低，Wine与PTB-XL升高；50%混合下6个降低，Credit与PTB-XL升高。不能把“strength更大”解释成所有攻击下更鲁棒。

在50%更新条件，较小参数的各项已测用途代价均不高于较大参数的情况出现在6/8个数据集。Wine和PTB-XL的模型结果构成取舍：PTB-XL的macro-F1下降从0.0742744缩小为0.0191712个百分点，但数值与波形变化增加，50%删除BER还从28.6979%升至35.3646%。模型损失、科学影响及保护效果需要一起报告。

### 3.2 Shehab：同一个参数对不同攻击的作用相反

固定Forest8192×10、64位，其余参数一致：

{md(shehab_table)}

预算从0.25增至0.5，删除和更新后的BER降低，置零后的BER却升高；数值失真和模型损失均增加。若只要求50%删除的平均BER≤5%，0.375是五个已测点中首个满足要求的值，不能据此称为连续最优参数，也不保证每次BER≤5%。

### 3.3 其他系列与仍不能回答的部分

Forest的Sion执行参数bound_C从5增至10，总NRMSE从0.0382060增至0.0727587；50%更新BER从48.1076%降至45.0521%，仍高于本分析全部示例上限。50%删除和混合反而升高。其旧参数摘要含封装默认值10，本版使用原生执行状态与parameter_value中的5、10，完整封装记录保留。

SCPW的residual_fraction从0.00075增至0.001，50%更新BER从5.0174%降至4.9479%，模型F1均不变，但后一个配置的原始到水印数据总NRMSE仍缺失。可以报告恢复变化，不能声称“几乎没有用途代价”。这个缺项首先需要从已有评分来源核清；本轮没有重算用途或追加实验。

存在性检测没有同输入、同阈值的多参数共同攻击系列；零水印的注册规模变化又伴随输入变化。因此，本轮能扩展这两类方法的条件性选择依据，尚不能提供严格的单参数收益结论。

## 4. 跨数据集规律及代表案例

跨数据集结论以数据集为单位汇总，不把攻击次数当作更多数据集，不按平均名次选择方法。

{md([dict(编号=x['结论编号'],结论=x['结论'],适用范围=x['适用范围']) for x in claims if x['结论编号'] in ['S01','S02','S06','S07']])}

这些证据覆盖关系表、环境时间序列、运动传感器、气象网格、水文窗口、心电和表达矩阵等已测输入，但数据类型与样本规模、消息冗余及接口实现同时变化。不能把数据集间差异直接归因于“数据类型”，也不能声称已证明某方法适合某一整类数值数据。

代表案例从上述完整分析中选择，分别解释不同的选择情形：

### 案例A：OISST，参数增加但保护收益停滞

{md(oisst_table)}

QIM四个参数点在更新、替换和置零10%～90%下均BER=0。因此，在这些攻击要求及已测三项用途下，strength=1的代价最低。该结论使用整记录共同攻击，不再以固定幅度稀疏扰动作为主要依据。50%混合下strength=5→10的BER从39.3924%变为39.4618%，也保留了非单调反例。

### 案例B：ERA5，改变攻击要求会改变方法选择

{md(era_table)}

若只要求50%置零后BER=0，SDHSW的三项已测用途代价均更低；若还要求50%更新后BER=0，SDHSW被排除，QIM仍满足。两种选择都来自同一输入组，不能脱离攻击要求说其中一种方法全面更好。

### 案例C：RNA-Seq，恢复效果相同但用途各有取舍

{md(rna_table)}

三者50%更新后BER均为0。WATERMILL的三项已测用途代价均优于高强度QIM，但相对于低强度QIM，WATERMILL数值失真与排序变化较小、Top20集合变化较大。应按所有者关注集合成员还是整体排序来保留候选，不计算综合排名。

### 案例D：PTB-XL与RNA-Seq存在性检测，保留反向变化

PTB-XL用于展示“增大参数后模型损失减少，但删除BER及波形影响增加”；RNA-Seq的AK/B2Mark用于展示“更高检出率需要更大的数值变化”。两者均不能只选一个指标给出优劣结论，实际值见第2.2、3.1节及“代表案例”工作表。

## 5. 可写入论文的范围与剩余缺项

当前可以写出：相同输入和任务下，攻击要求如何改变候选；参数收益在哪些条件出现、停滞或反向变化；这些观察在哪些数据集重复、在哪些数据集不成立。每条结论均对应[结论与证据](../reports/rp1_common_protection_comparison_v2/结论与证据.csv)及可追溯条件ID。

仍需明确的限制是：SCPW高参数点总NRMSE缺失；存在性配置部分科学用途评分缺失；检测和零水印尚无严格的同输入多参数系列；当前接口不支持的删除攻击不能计为成功；随机噪声仍未补充。以上限制决定结论范围，不自动构成新的实验任务。主结论无需等所有历史缺项补齐后才撰写。

本版保留[旧分析快照](../reports/rp1_common_protection_comparison_v2/archive/RP1_Common_Protection_Comparison.md)，但攻击后的方法与参数选择以本版为准。统计解释及完整性检查见[核查报告](../reports/rp1_common_protection_comparison_v2/verification.md)；分析脚本只读取已保存的CSV、JSON，不调用实验实现。
'''
    (ROOT/'docs/RP1_Common_Protection_Comparison.md').write_text(report,encoding='utf-8')

    old_paper=(archive/'RP1_Paper_Ready_Conclusions.md').read_text()
    supplemental=old_paper.split('## C04：')[1].split('## C06：')[0]
    supplemental='## C04：'+supplemental
    supplemental=supplemental.replace('成品','水印数据')
    paper=f'''# 可写进论文的具体结果（现有证据版）

更新：共同攻击系统分析v2。以下主要结论来自最近9个数据集的共同攻击结果及Forest既有主实验，使用原始数据到水印数据的总用途影响。完整比较见[方法与参数比较](RP1_Common_Protection_Comparison.md)，配置编号、全部参数和逐条件数值见[结论与证据表](../reports/rp1_common_protection_comparison_v2/结论与证据.csv)。本轮没有新增实验或综合排名。

建议围绕两个实证问题组织正文：**相同保护要求下哪些方法的用途代价更低；参数增加在什么条件下换来保护收益。** 不把“覆盖了多少攻击记录”作为主要研究结论。

## C01：共同攻击要求会改变候选方法

对应证据S01、S04、S05。8个非Forest数据集的已测QIM参数在50%更新、替换和置零攻击下均BER=0，但Forest512×10、strength=1在50%更新下平均BER为14.8611%。因此不能把一个方法在其他数据集上的成功直接推广到Forest，也不能以数值失真最小作为唯一选择依据。

在同一ERA5输入组中，可以更具体地给出选择：

{md(era_table)}

若要求50%置零后BER=0，SDHSW的三项已测用途代价均低于QIM strength=1；若还要求50%更新后BER=0，则QIM仍满足，SDHSW不满足。这里比较的是具体配置，不是相同失真预算下的算法最优性能；微小模型差值未做显著性检验。

## C02：参数收益取决于攻击条件，不能概括为越大越鲁棒

对应证据S02、S08。QIM strength从1增至10，8个数据集的NRMSE均增加，为原来的1.8399～8.1850倍；6个有科学评分的数据集，其已测科学影响均加大。

在50%更新、替换、置零下，两个参数的BER均为0。90%更新下，5个数据集BER降低，3个持平；50%删除下6个降低，Wine与PTB-XL升高。PTB-XL的50%删除BER从28.6979%升至35.3646%，但模型macro-F1下降从0.0742744缩小为0.0191712个百分点。这是保护、模型与科学用途之间的具体取舍。

Forest的Shehab提供同一参数对不同攻击方向相反的证据：

{md(shehab_table)}

0.375是五个已测点中首个满足“50%删除平均BER≤5%”的参数，F1下降0.438647个百分点；不能据此推断连续最优参数或每次攻击均达标。

## C03：OISST的QIM已有可用的低强度选择证据

对应证据S03。同一932×464×1输入、64位消息，四个QIM参数在更新、替换、置零10%～90%下均BER=0：

{md(oisst_table)}

在这些保护要求及已测三项用途指标下，strength=1是四个点中代价最低的候选。strength=10没有额外恢复收益，却使MHW成员变化从0.204598%增至1.645207%，DHW变化RMSE从0.0313023增至0.0977203 ℃·周。删除与混合结果仍较差，不能把此建议推广到删除恢复或一般随机噪声。早期固定幅度扰动结果仅保留为历史补充，不再作为本结论的主要依据。

## C06：零水印已具备共同攻击证据，但两个保护任务的结论不同

对应证据S07。Camara与KhanHusain各覆盖9个数据集、13个实际输入组、325个攻击条件；每个条件的有效篡改均被检出，攻击后错误密钥未被接受，可作为本轮10%～90%篡改检测的候选。结果不能证明更弱篡改也会被检出，且不表示所有方法使用相同注册规模。

BC在Wine的更新／置零条件，以及DCT在OISST的更新／置零条件，五档强度下篡改检出率均为0。DCT在RNA-Seq无攻击错误密钥27/27被接受，即使攻击后能拒绝，也不能据此认定身份核验可靠。

Zhao的225个共同攻击条件下来源核验接受率仅0～12.2222%，不支持当前配置攻击后继续识别来源。CuiXu只在RNA-Seq及Wine、CAMELS部分小规模输入的少量低强度条件下满足观察要求，不能给出普遍来源保持建议。零水印不修改数据是机制性质，不构成保护可靠性的证据。

## C07：RNA-Seq可以按具体用途保留不同的达标候选

对应证据S05。同一64×512输入、64位，50%更新下：

{md(rna_table)}

WATERMILL与低强度QIM均满足恢复要求，但WATERMILL的Top20集合保持较弱、数值和整体排序变化较小。若所有者重点关注Top20成员，低强度QIM值得保留；若关注数值失真与整体排序，WATERMILL值得保留。用途容差尚未给定，因此这些是条件性候选，不是全局最优结论。

## C08：存在性检测能够给出检出率与用途代价的取舍

对应证据S06。AK在9个数据集无攻击均3份通过，在50%五类攻击下每条件检出率95.5556%～100%，错误密钥误报0～2/90。B2Mark仅RNA-Seq的无攻击三份全部通过；PKF、TabularMark、MomentCorr当前配置没有相应无攻击通过证据。

RNA-Seq同一64×512输入、50%更新下，AK与B2Mark检出率分别为95.5556%、100%，错误密钥均0/90，NRMSE分别为0.000265080、0.00344320，模型macro-F1均不变。该结果支持按检出要求和数值容差选择候选；本批科学用途未评分，不能给出表达集合保持结论。观察误报率不等于总体误报率，也不等于ROC-AUC。

## 仍然有效的无攻击补充结果

以下C04、C05属于原有22个数据集的用途结果，保留其无攻击范围；它们不加入本轮同条件抗攻击候选。

{supplemental}
## 论文表述边界

- 不写“某方法在所有数值数据上最优”或“增大参数一定提高鲁棒性”。
- 不用不同输入规模、消息长度、检测任务的结果计算总排名；不把9个数据集的现象直接归因于数据类型。
- 不把同一输入的多次攻击视为独立数据集，也不把平均BER达标写成每次均达标。
- 不把零次观察误报写成总体误报率为0；不将攻击前用途保持写成攻击后用途保持。
- 保留失败、异常、不支持和缺项：包括SCPW高参数总NRMSE、部分存在性科学用途，以及检测／零水印同输入多参数证据。

验证状态：ANALYZED。本轮重算的是统计汇总与条件比较，没有重跑实验。见[核查报告](../reports/rp1_common_protection_comparison_v2/verification.md)。旧版结论已[归档](../reports/rp1_common_protection_comparison_v2/archive/RP1_Paper_Ready_Conclusions.md)。
'''
    (ROOT/'docs/RP1_Paper_Ready_Conclusions.md').write_text(paper,encoding='utf-8')

    guide=save('阅读说明',[dict(顺序=1,工作表='方法选择阅读表',用途='每个数据集QIM所在比较组；50%攻击下的候选，其他组见明细'),
        dict(顺序=2,工作表='QIM参数选择阅读表',用途='8个数据集参数端点的保护收益及用途代价'),
        dict(顺序=3,工作表='结论与证据',用途='跨数据集规律、反例及逐条件证据'),dict(顺序=4,工作表='代表案例',用途='全量分析后选例；不是全部结果'),
        dict(顺序=5,工作表='检测与零水印可选范围',用途='各输入、各攻击的全部满足观察要求强度；两种情景分别报告'),
        dict(顺序=6,工作表='全部条件与用途',用途='按条件ID查BER、异常、检出、误报和用途原始数值；BER为0～1比例')])
    overview=['阅读说明','方法选择阅读表','QIM参数选择阅读表','结论与证据','代表案例']
    detail=['方法选择汇总','参数系列攻击结果','检测与零水印可选范围','可比条件与无攻击审查','相邻参数保护与用途变化','参数全部已测点与缺项','消息恢复条件筛选','检测与零水印条件筛选','达标配置用途对照','跨数据集恢复范围','全部条件与用途','已有缺失与不支持']
    from scripts.rp1 import analyze_results_systematically_v1 as excel
    excel.OUT=OUT;excel.make_workbook([(n,rd(n)) for n in overview+detail])
    (OUT/'三张系统分析表.xlsx').replace(OUT/'共同保护要求下的方法与参数比较.xlsx')
    (OUT/'report_manifest.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'docs/RP1_Common_Protection_Comparison.md',ROOT/'docs/RP1_Paper_Ready_Conclusions.md']},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(claims=len(claims),representative_rows=len(case_rows),sheets=len(overview+detail)),ensure_ascii=False))


if __name__=='__main__':main()
