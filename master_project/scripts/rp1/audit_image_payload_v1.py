"""Publish candidate identity/deduplication decisions; no experiment execution."""
from pathlib import Path
import csv
import json

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_image_payload_v1'

# Specific source-supported distinctions and unresolved details, not title counts.
DECISIONS={
28:('Zhang2011','LSB消息写入','AK、Li2005同属低位族；图像转比特不产生新嵌入机制。数值分支与Li的密钥/买方编码不同，不能认领同一原论文。',
    '仅数值分支；公共ID哈希选行/字段/64个消息位置；最低位写入；多数投票。具体哈希序列与选择规则为本项目明确指定，未称原文规则。',
    '原文算法的分组、位选择与提取细节；是否具有现有LSB未覆盖的独立步骤。',
    'Zhang2011-numeric-profile','provisional_profile','综述§II-F1(c)/表5及原摘要；原全文访问未成功'),
29:('Huang2009-cluster','聚类同步＋低位写入','与Shehab/Sion的统计约束分组不同：k-means决定定位。不能只复用哈希分组而声称实现聚类方案。',
    '保留训练集归一化、聚类中心/标签同步和奇偶写入；先确认检测是否重聚类及簇编号稳定性。',
    'k选择、簇排序、中心侧信息、攻击后同步与逐位投票原算法。',
    '', 'pending_original_details','综述§II-F1(c)/表5；未取得独立原算法全文'),
30:('ATBaM2008','置乱消息＋固定字段哈希分组','Arnold是消息编码；与Zhang低位族共享基础写入。固定字段/组到位位置映射是配置区别，不把置乱本身当作额外独立baseline。',
    '8×8二值消息；Arnold矩阵[[1,1],[1,2]]迭代5次；64哈希组；固定训练可修改字段；本项目声明组号mod3选择低位。',
    '原文Arnold参数、分组和图像序号到位位置公式；当前mod3是实验映射，不是已核实的原公式。',
    'ATBaM-numeric-profile','provisional_profile','综述§II-F1(c)/表5、作者出版目录/摘要；原全文访问未成功'),
31:('Hu2009','多字段图像消息低位族','综述明确与ATBaM相关，但取消固定字段及图像顺序定位，并增加用途检查；是相关改进，不能直接按同一方法合并或无证据另计。',
    '可复用数值编码和检测接口；保留非固定字段选择及约束回退，需核对与已有受约束低位适配是否实际等价。',
    '字段选择、位定位、约束定义与提取同步。',
    '', 'pending_original_details','综述§II-F1(c)/表5'),
32:('Zhou2007','消息头同步＋消息体嵌入','与Hu共享低位嵌入，但消息头参与分组及对抗重复嵌入是独立协议差异，不能用普通随机payload替代后认领。',
    '接口必须分离头/体、计入完整消息和侧信息；明确公开ID与验证者已知头；避免检测读取真实payload定位。',
    '头生成、头到组映射、验证者信息、重复嵌入攻击/仲裁机制。',
    '', 'pending_original_details','综述§II-F1(c)/表5'),
33:('Gort2017','MSB同步＋多字段低位补偿','是Sardroudi2010单字段机制的多字段及失真控制扩展；区别于现有HGW/QIM及DCT。2020/2022的其他虚拟键、分位数扩展不计入本实现。',
    '作者数值流程：元组/字段筛选、MSB生成属性哈希、像素XOR、LSB写入、低位补偿、位宽/范围检查。SHA256子函数、负数符号绝对值、64位消息、工程预算均明确适配。',
    '原2017论文子函数未给出可直接复用代码；本项目序列化/哈希域分离按适配协议实现，不宣称逐式相同。',
    'Gort2017-adapted','implemented_author_mechanism_adaptation','作者上传2017正文流程及2020学位论文§4.1.1/§4.2.1、位补偿实例'),
34:('Sardroudi2010','MSB异或＋单字段低位写入','与Gort2017属于明确的前后关系：单字段、单低位补偿范围；优先作为该族的机制对照，未实际实现前不计额外baseline。',
    '若取得原算法，使用单字段、MSB异或及邻接低位补偿；不能仅把Gort字段数改为1就宣称完整复现。',
    '原文精确选位、单个补偿位、属性选择和恢复规则。',
    '', 'family_component_pending','综述表5、Gort原作者对基础算法及补偿差异的说明'),
36:('DCT2010-relational','关系表变换域','与DEM-DCT和DCT2018零水印对象/功能不同；共享DCT算子不是重复方法。',
    '需要定义表行稳定排序、分块、系数与消息映射、逆变换、舍入与约束；按关系表结构适配。',
    '系数选择、嵌入强度、检测是否需要原始值、行增删同步与反变换约束原算法。',
    '', 'pending_original_details','综述表5及原文文献身份；不以DEM-DCT代码替代')
}


def main():
    source=ROOT/'reports/rp1_rani2022_coverage_audit_v1/survey_table_inventory.csv'
    original={int(r['paper_ref']):r for r in csv.DictReader(source.open(encoding='utf-8-sig'))}
    rows=[]
    for ref,parts in DECISIONS.items():
        name,family,dedup,adapt,gap,implementation,status,evidence=parts
        r=original[ref]
        rows.append(dict(paper_ref=ref,candidate=name,title=r['title'],doi=r['doi'],source_url=r['url'],
            protected_object='numerical relational attributes; image is message',family=family,
            existing_overlap_and_dedup=dedup,adaptation_plan=adapt,unresolved_details=gap,
            implementation=implementation,decision=status,source_evidence=evidence,
            count_as_new_independent_baseline=ref==33,scope_eligible=True))
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'candidate_mechanism_audit.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (OUT/'candidate_mechanism_audit.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    lines=['# 8项候选的机制去重与适配核查','',
        '范围核查8/8完成；这不表示8项原论文算法全文均已核实或8个独立方法均已实现。',
        '本轮执行1个作者机制适配＋2个明确的文献机制实验配置；其余5项保留具体原算法缺口。图像消息不构成图像数据水印。', '',
        '| 候选 | 机制/去重结论 | 本轮处理 |', '|---|---|---|']
    for r in rows:
        lines.append(f'| [{r["candidate"]}]({r["source_url"]}) | {r["existing_overlap_and_dedup"]} | {r["decision"]} |')
    lines+=['','## 实现身份与禁止替代','',
        '- Zhang2011：只实现数值低位核心，原文的文本CR/LF分支不纳入。选列/分组/投票当前是声明的实验规则，不将AK或Li原代码改名为Zhang。',
        '- ATBaM：置乱消息不证明更强的数值鲁棒性或密码安全；未核实的位映射明确登记，当前组号mod3规则不能引用为原论文算法。',
        '- Gort2017：复用作者阐述的数值流程及低位补偿，保留多属性和MSB同步机制。哈希子函数、64位随机二值消息、负数符号保持和公共ID是本项目适配。作者学位论文还含文本、虚拟键、分位数扩展，这些不纳入2017身份。',
        '- Huang的聚类、Zhou的消息头/仲裁、DCT的系数及逆变换，均不能靠通用LSB实现代替。',
        '- Sardroudi与Gort属于同一算法族的不同版本，只有落实原算法差异后才可分别统计；共享代码本身不构成重复。',
        '- [35] Al-Haj–Odeh2008保护多词文本，仍在数值范围外；不在这8项中。', '',
        '## 依据与访问限制','',
        '- 用户提供的[综述全文](../../【2022】Comparative%20Analysis%20of%20Relational%20Database.pdf)，§II-F1(c)、表5、参考文献[28]–[36]；原始[提取文本](../rp1_rani2022_coverage_audit_v1/sources/paper_extracted.txt)。',
        '- [Gort2017作者上传正文](https://www.researchgate.net/publication/317595659_A_Minimum_Distortion_High_Capacity_Watermarking_Technique_for_Relational_Data)的公开检索正文与流程；直接PDF访问403，未伪称已下载该会议PDF。',
        '- [作者2020学位论文](https://inaoe.repositorioinstitucional.mx/jspui/bitstream/1009/1971/1/PerezGoML.pdf)，数值机制§4.1.1/§4.2.1；[本地原文](sources/gort_thesis.pdf)、[提取正文](sources/gort_thesis.txt)、[下载状态及哈希](sources/retrieval.json)。不把论文下载页面时间当发表年份。',
        '- [ATBaM作者出版记录](https://wangchaokun.github.io/pub.htm)确认文献身份。Zhang/ATBaM全文仍待获取，已向用户询问本地路径；该限制不阻止明确标注的机制配置比较。',
        '', '完整适配规则、未解决细节见[机器可读表](candidate_mechanism_audit.csv)。']
    (OUT/'candidate_mechanism_audit.md').write_text('\n'.join(lines)+'\n')
    print('AUDITED',len(rows))


if __name__=='__main__':main()
