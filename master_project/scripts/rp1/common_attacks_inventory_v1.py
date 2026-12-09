"""Inventory existing evidence before filling the nine-dataset main-attack panel."""
from pathlib import Path
import csv, json, collections
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'reports/rp1_common_attacks_v1'
ATTACKS = dict(delete='删除', update='更新', replace='替换', zero='置零', multifaceted='混合')
DATASETS = ['D01','D04','D08','D14','D18','D19','D20','D21','D24']

def readcsv(p):
    return list(csv.DictReader(open(ROOT/p, encoding='utf-8-sig')))

def writecsv(path, rows):
    if not rows: return
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    master=readcsv('reports/rp1_protection_utility_master_v2/results_master.csv')
    evidence=collections.defaultdict(list)
    for r in readcsv('reports/rp1_protection_utility_master_v2/attacks_by_configuration.csv'):
        if r['attack'] in ATTACKS: evidence[r['config_id'],r['attack']].append(r)
    planned={}
    for family in ['protection','presence_attack','zero_attack']:
        p=ROOT/f'configs/rp1/{family}_extension_v1/protocol.json'
        for j in json.loads(p.read_text())['jobs']: planned[j['config_id']]=family
    rows=[]
    for r in master:
        for attack, label in ATTACKS.items():
            old=evidence[r['config_id'],attack]
            levels=sorted({int(float(x['level_percent'])) for x in old})
            status='已有' if levels==[10,30,50,70,90] else '缺失'
            reason='已汇总的 Forest 整记录主实验；保留原随机协议及来源。' if status=='已有' else '没有与五档整记录主实验匹配的完整结果。'
            if '不兼容' in r['clean_status']:
                status='不支持'; reason='当前输入或实现不兼容，未生成可核验的水印数据。'
            elif r['dataset']=='D24' and attack in ('delete','multifaceted') and int(r['unsupported_planned_points'] or 0):
                status='不支持'; reason='现有接收器未实现删除后的记录识别或对齐；不补零、不提供删除前位置。'
            elif r['config_id'] in planned and attack in ('delete','multifaceted'):
                if r['method'] in ('HGW','SDHSW','WATERMILL','PKF','TabularMark'):
                    status='不支持'; reason='当前接口依赖固定位置、固定分组或等长原始数据，未验证紧凑删除后的原生提取。'
            if not r['sources'] and status=='缺失': reason='缺少成功注册记录或水印数据；保留缺项，不能直接补攻击。'
            if r['config_id'] in planned and r['dataset']=='D21' and r['method'] in ('HGW','SDHSW') and attack in ('update','replace','multifaceted'):
                status='不支持';reason='当前水印输入覆盖全部开发样本，无与输入分离的开发供体；不能按本轮协议实施整记录更新/替换。混合攻击也受限。'
            rows.append(dict(数据集=r['dataset'],名称=r['dataset_name'],配置ID=r['config_id'],方法=r['method'],功能=r['function'],参数来源=r['origin'],参数=r['parameter_summary'],攻击=label,攻击代码=attack,
                补测前状态=status,已有强度百分比=','.join(map(str,levels)),已有观测数=sum(int(x['observations']) for x in old),
                本轮范围='是' if r['config_id'] in planned else '否',无攻击结果=r['clean_status'],说明=reason,
                结果来源=';'.join(sorted({x['source'] for x in old})),配置来源=r['sources']))
    writecsv(OUT/'补测前逐配置清单.csv',rows)
    sums=[]
    for did in sorted({r['dataset'] for r in master}):
        for code,label in ATTACKS.items():
            group=[r for r in rows if r['数据集']==did and r['攻击代码']==code]; counts=collections.Counter(r['补测前状态'] for r in group)
            sums.append(dict(数据集=did,名称=group[0]['名称'],攻击=label,已有=counts['已有'],缺失=counts['缺失'],不支持=counts['不支持'],本轮补齐配置数=sum(r['本轮范围']=='是' and r['补测前状态']=='缺失' for r in group)))
    writecsv(OUT/'补测前数据集汇总.csv',sums)
    # Other historical experiments remain discoverable but are not silently
    # substituted for current configurations or for a different attack unit.
    historical=[dict(数据集='D15',来源='configs/rp1/hydraulic_attacks_v2/protocol.json',说明='四类攻击；更新和置零按单元格，删除/替换按完整周期；无混合，非本轮协议。'),
                dict(数据集='D24',来源='configs/rp1/covertype_robustness_v1/protocol.json',说明='早期更新/置零按单元格；不能替代整记录主实验。'),
                dict(数据集='9个近期数据集',来源='configs/rp1/protection_extension_v1/protocol.json',说明='固定幅度数值扰动为补充结果，不计入五类共同攻击。'),
                dict(数据集='9个近期数据集',来源='configs/rp1/zero_attack_extension_v1/protocol.json',说明='零水印已有1/5/10%删除及单字段更新；不等于10/30/50/70/90%五类共同攻击。')]
    writecsv(OUT/'历史协议说明.csv',historical)
    print(json.dumps(dict(rows=len(rows),datasets=len(sums)//5,planned_configurations=len(planned),status=dict(collections.Counter(r['补测前状态'] for r in rows))),ensure_ascii=False))

if __name__=='__main__': main()
