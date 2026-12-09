"""Export existing comparable groups for the read-only console; no experiments."""
import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'reports/rp1_common_protection_comparison_v4'
DEST = ROOT / 'apps/watermark-console/public/data/evidence.json'

def rows(name):
    with (SOURCE/name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def number(value):
    return float(value) if value not in ('', None) else None

def main():
    audit = rows('可比条件与无攻击审查.csv')
    attacks = rows('全部条件与用途.csv')
    coverage = rows('已有缺失与不支持.csv')
    datasets = []
    for name, domain in [('OISST', '海洋'), ('ERA5', '气象'), ('RNA-Seq', '生物医学')]:
        anchor = next(r for r in audit if r['名称'] == name and r['方法'] == 'QIM')
        group = [r for r in audit if r['比较组'] == anchor['比较组']]
        candidates = []
        for r in group:
            conditions = []
            for a in attacks:
                if a['配置输入ID'] != r['配置输入ID']:
                    continue
                conditions.append(dict(id=a['条件ID'], attack=a['攻击代码'], attackLabel=a['攻击'], intensity=int(a['强度百分比']),
                    ber=number(a['BER均值']), berMin=number(a['BER最小']), berMax=number(a['BER最大']),
                    valid=number(a['BER有效次数']), count=number(a['观测数']), errors=number(a['解码异常次数']),
                    source=a['来源'], unit=a['攻击单位']))
            status = {a['攻击代码']: dict(status=a['当前状态'], reason=a['当前说明']) for a in coverage if a['配置ID']==r['配置ID']}
            science = json.loads(r['科学指标'] or '[]')
            strength = re.search(r'strength=([\d.]+)',r['参数'])
            candidates.append(dict(id=r['配置输入ID'],configId=r['配置ID'],method=r['方法'],parameterText=r['参数'],
                parameter=number(strength.group(1)) if strength else None,cleanBer=number(r['无攻击BER最大']),cleanPass=r['无攻击通过']=='True',
                nrmse=number(r['输入总NRMSE']),taskMetric=r['模型指标'],taskDelta=number(r['模型变化均值']),taskStatus=r['模型状态'],
                science=science,conditions=conditions,coverage=status))
        scope=json.loads(anchor['评分范围'])
        datasets.append(dict(id=anchor['数据集'],name=name,domain=domain,group=anchor['比较组'],shape=json.loads(anchor['输入形状']),
            hash=anchor['输入哈希'],messageBits=int(anchor['消息位数']),originalRequired=anchor['比较用原始数据依赖']=='True',
            fields=scope.get('fields',{}).get('field_names',[]),scoring=scope,exportProtocol=anchor['导出条件'],candidates=candidates,
            outsideGroup=[dict(method=r['方法'],shape=r['输入形状'],messageBits=r['消息位数'],group=r['比较组']) for r in audit if r['名称']==name and r['功能']=='message' and r['比较组']!=anchor['比较组']]))
    filenames=['可比条件与无攻击审查.csv','全部条件与用途.csv','已有缺失与不支持.csv']
    sources=[dict(path=str((SOURCE/n).relative_to(ROOT)),sha256=hashlib.sha256((SOURCE/n).read_bytes()).hexdigest()) for n in filenames]
    payload=dict(schemaVersion=1,kind='historical_results',protocol='共同保护要求比较 v4（历史多次观测）',
        note='攻击 BER 保留历史均值、范围与有效次数；用途为原始数据到攻击前水印数据的总影响。历史编码及重复协议不代表新实验规则。阈值为用户交互条件，不是领域合格标准。',
        sources=sources,datasets=datasets)
    DEST.parent.mkdir(parents=True,exist_ok=True)
    DEST.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'datasets':len(datasets),'configurations':sum(len(d['candidates']) for d in datasets),'destination':str(DEST)},ensure_ascii=False))

if __name__=='__main__':
    main()
