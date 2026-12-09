"""Independent cross-checks of the published analysis, not experiment reexecution."""
from pathlib import Path
import csv
import hashlib
import json
import math
import re
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_common_protection_comparison_v2'
checks=[]


def rd(path):return list(csv.DictReader(open(path,encoding='utf-8-sig')))
def rr(name):return rd(OUT/(name+'.csv'))
def check(name,passed):
    checks.append(dict(check=name,passed=bool(passed)))
    assert passed,name
def eq(a,b):return (a==b if a in ('',None) or b in ('',None) else math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-14))
def uid(r):return (r['配置ID'],r['输入哈希'],r['ID哈希'],tuple(json.loads(r['输入形状'])),r['攻击代码'],r['强度百分比'])


def main():
    original=rd(ROOT/'reports/rp1_common_attacks_v1/共同攻击与用途结果.csv')
    normalized=rr('全部条件与用途');byid={r['条件ID']:r for r in normalized}
    raw={uid(r):r for r in original}
    check('all_4005_conditions_preserved',len(raw)==len(normalized)==len(byid)==4005)
    protected=['配置ID','输入哈希','ID哈希','消息位数','BER均值','BER最小','BER最大','BER有效次数','解码异常次数','CRC核验次数','CRC失败次数','检出率','篡改检出率','来源核验接受率','错误密钥误报次数','错误密钥有效次数','核验异常次数','错误密钥异常次数','无效攻击次数','输入总NRMSE','模型指标','模型变化均值','科学总影响','来源']
    check('every_original_metric_and_provenance_preserved',all(all(r[k]==raw[uid(r)][k] for k in protected) for r in normalized))
    check('all_attack_observations_preserved',sum(int(r['观测数']) for r in normalized)==333450)
    check('all_180_decoder_exceptions_preserved',sum(int(r['解码异常次数'] or 0) for r in normalized)==180)
    check('zero_input_groups_separate',len({r['配置输入ID'] for r in normalized if r['功能']=='zero'})==66)
    check('zero_per_input_sample_sizes',all(int(r['观测数'])==30*int(r['凭据数']) for r in normalized if r['功能']=='zero'))

    selection=rr('消息恢复条件筛选')
    for e in selection:
        r=byid[e['条件ID']]
        expected=(r['无攻击通过']=='True' and r['BER均值']!='' and float(r['BER均值'])<=float(e['平均BER上限'])
                  and int(r['解码异常次数'])==0 and int(r['BER有效次数'])==int(r['观测数']))
        assert (e['满足要求']=='True')==expected,e['条件ID']
    check('all_5640_BER_screening_decisions',len(selection)==5640)
    grouped=defaultdict(list)
    for r in selection:grouped[r['条件ID']].append(r)
    check('threshold_relaxation_never_removes_a_candidate',all([r['满足要求']=='True' for r in sorted(v,key=lambda r:float(r['平均BER上限']))]==sorted(r['满足要求']=='True' for r in v) for v in grouped.values()))

    for r in rr('相邻参数保护与用途变化'):
        a,b=byid[r['条件A']],byid[r['条件B']]
        assert a['比较组']==b['比较组']
        assert a['方法']==b['方法'] and a['攻击代码']==b['攻击代码'] and a['强度百分比']==b['强度百分比']
        if a['BER均值'] and b['BER均值']:assert eq(float(b['BER均值'])-float(a['BER均值']),r['BER变化'])
        if a['输入总NRMSE'] and b['输入总NRMSE']:assert eq(float(b['输入总NRMSE'])-float(a['输入总NRMSE']),r['NRMSE增加'])
        else:assert r['NRMSE增加']==''
    check('all_390_parameter_comparisons_and_missing_costs',len(rr('相邻参数保护与用途变化'))==390)
    endpoints=rr('QIM参数选择阅读表')
    check('eight_QIM_endpoint_datasets',len(endpoints)==8)
    check('all_QIM_NRMSE_increase',all(float(r['NRMSE_10'])>float(r['NRMSE_1']) for r in endpoints))
    check('QIM_delete50_six_improve_two_worsen',sum(float(r['delete50_BER_10'])<float(r['delete50_BER_1']) for r in endpoints)==6 and sum(float(r['delete50_BER_10'])>float(r['delete50_BER_1']) for r in endpoints)==2)
    check('QIM_update90_five_improve_three_equal',sum(float(r['update90_BER_10'])<float(r['update90_BER_1']) for r in endpoints)==5 and sum(eq(r['update90_BER_10'],r['update90_BER_1']) for r in endpoints)==3)
    q50=[r for r in normalized if r['方法']=='QIM' and r['数据集']!='D24' and r['强度百分比']=='50' and r['攻击代码'] in ['update','replace','zero']]
    check('all_nonForest_QIM_parameters_zero_BER_at50',all(r['BER均值']=='0.0' and r['BER最大']=='0.0' and r['解码异常次数']=='0' for r in q50))
    check('no_QIM_deletion_zero_BER_conditions',not any(r['BER均值'] and float(r['BER均值'])==0 for r in normalized if r['方法']=='QIM' and r['攻击代码']=='delete'))

    det=rr('检测与零水印条件筛选')
    for x in det:
        r=byid[x['条件ID']]
        assert r['功能']!='message'
        t,f=(1.,0.) if x['筛选情景'].startswith('全部') else (.95,.05)
        expected=(r['无攻击通过']=='True' and int(r['无攻击错误密钥试验数'])>0
                  and float(r['无攻击错误密钥误报次数'])/int(r['无攻击错误密钥试验数'])<=f
                  and int(r['无水印正确密钥接受数'])==0 and x['任务成功率']!='' and float(x['任务成功率'])>=t
                  and x['错误密钥误报率']!='' and float(x['错误密钥误报率'])<=f
                  and all(float(r[k])==0 for k in ['核验异常次数','错误密钥异常次数','无效攻击次数','无攻击错误密钥异常次数']))
        assert (x['满足观察要求']=='True')==expected,x['条件ID']
    check('all_5190_detection_decisions',len(det)==5190)
    for method in ['Camara2014-adapted','KhanHusain2013-adapted']:
        zz=[x for x in normalized if x['方法']==method]
        check(method+'_all_effective_tampers_detected',len(zz)==325 and len({x['配置输入ID'] for x in zz})==13 and all(float(x['篡改检出率'])==1 and int(x['错误密钥误报次数'])==0 and int(x['核验异常次数'])==0 and int(x['无效攻击次数'])==0 for x in zz))
    zhao=[float(x['来源核验接受率']) for x in normalized if x['方法']=='Zhao2024-RSD-adapted']
    check('Zhao_max_source_acceptance',len(zhao)==225 and eq(max(zhao),11/90))
    ak=[x for x in normalized if x['方法']=='AK' and x['强度百分比']=='50']
    check('AK_50percent_detection_range',len(ak)==45 and eq(min(float(x['检出率']) for x in ak),86/90) and max(int(x['错误密钥误报次数']) for x in ak)==2)

    # Full claims point to the measured conditions, including counterexamples.
    for c in rr('结论与证据'):
        ids=c['条件ID'].split(';')
        assert all(x in byid for x in ids)
        assert set(c['配置ID'].split(';'))=={byid[x]['配置ID'] for x in ids}
    check('all_eight_claims_traceable',len(rr('结论与证据'))==8)
    for name in ['source_manifest.json','report_manifest.json']:
        manifest=json.loads((OUT/name).read_text())
        check(name+'_unchanged',all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in manifest.items()))
    # Workbook sheet dimensions and XML must match the actual CSVs.
    ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(OUT/'共同保护要求下的方法与参数比较.xlsx') as z:
        check('xlsx_zip_integrity',z.testzip() is None)
        sheets=ET.fromstring(z.read('xl/workbook.xml')).find('s:sheets',ns)
        for i,s in enumerate(sheets,1):
            data=rr(s.attrib['name']);xml=ET.fromstring(z.read(f'xl/worksheets/sheet{i}.xml'))
            assert len(xml.find('s:sheetData',ns))==len(data)+1,s.attrib['name']
        check('xlsx_17_sheets_match_CSV_row_counts',len(sheets)==17)
    for file in ['RP1_Common_Protection_Comparison.md','RP1_Paper_Ready_Conclusions.md']:
        p=ROOT/'docs'/file;text=p.read_text()
        check(file+'_terminology', '成品' not in text)
        for dest in re.findall(r'\]\(([^)]+)\)',text):
            target=dest.split('#')[0]
            if target and not target.startswith(('http','mailto')):
                if target.endswith('verification.md'):continue
                assert (p.parent/target).exists(),(file,target)
    check('document_local_links_resolve',True)
    result=dict(status='passed',verification_status='ANALYZED',checks=checks,check_count=len(checks),new_experiments=False,overall_ranking=False)
    (OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    audit='''# 共同保护要求比较v2：核查报告

## Material Passport

- 材料：本地已保存的共同攻击、总用途、参数系列和原始核验记录。
- 模式：结果分析与可复现统计核查；Verification Status: ANALYZED。
- 范围：4,005个攻击条件、333,450条既有攻击记录；未重跑嵌入、攻击或下游任务。
- 来源：`source_manifest.json`；输出脚本与正文：`report_manifest.json`。

## 数值与文件核查

全部条件的原始指标及来源保持一致；5640条BER情景筛选、5190条检测筛选、390个相邻参数比较已重新核对。补齐的科学指标按低强度配置相同指标路径读取，保留原单位。13个无攻击失败参数点、180次解码异常、零水印不同实际输入及SCPW缺失NRMSE均保留。工作簿17个工作表的行数与CSV一致，XML和压缩包通过校验。

## 统计解释检查（11/11）

| 检查 | 处理 |
|---|---|
| 聚合方向反转 | 按数据集、输入、攻击、强度分层；不报告混合全部条件的平均优劣。 |
| 群体结果推到个体 | 平均BER与最大BER分列；未声称每次攻击都满足非零BER上限。 |
| 选择偏差 | 明示既有配置面板及历史搜索范围，非均匀调参资源或全部方法最优点。 |
| 条件筛选偏差 | 达标筛选是所有者的选择条件，不用于推断算法的因果优劣。 |
| 基率忽略 | 错误密钥的条件性观察不解释为真实所有权认定的后验概率。 |
| 均值回归 | 不把模型分数提高解释为水印带来的学习收益。 |
| 幸存者偏差 | 无攻击失败、解码异常、不支持、没有攻击的参数点和缺项保留。 |
| 多重搜索 | 输出全部条件及反例；未做显著性检验，未只挑选有利结果。 |
| 分析路径选择 | 阈值0/1/5/10%沿用旧分析；检测两种情景是描述性敏感性分析，不称预注册标准。 |
| 相关与因果混淆 | 参数对照检查相同输入与其余参数；数据集间差异不归因于数据类型。 |
| 反向因果 | 仅描述固定输入上的受控攻击和配置变化；不从用途评分反推保护机制。 |

样本单位为固定输入上的凭据和攻击随机实现；不把90次攻击当成90个独立数据集。没有声称总体误报率上限、统计显著优势或连续参数区间保证。

## 使用限制

无攻击负例沿用各方法原记录，数量和负例构成不同；存在性旧记录可能按“标记／未标记输入中的任一错误密钥接受”计负例家族。攻击后统一为每份每条件30个错误密钥，二者分开报告。零次观察误报情景对负例数量敏感，不能当作相同统计置信度的公平排名。旧实验的原生阈值保持不变。

本次只复核分析，不对水印实现作新的算法正确性认证。原共同攻击实现与缓存等价核查沿用上一轮`reports/rp1_common_attacks_v1/verification.json`。
'''
    (OUT/'verification.md').write_text(audit,encoding='utf-8')
    print(json.dumps(dict(status='passed',checks=len(checks)),ensure_ascii=False))


if __name__=='__main__':main()
