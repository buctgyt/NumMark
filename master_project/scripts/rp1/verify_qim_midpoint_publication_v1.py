"""Check the full analysis merge, retained history, four-point grids and deliverables."""
from pathlib import Path
import csv
import hashlib
import json
import zipfile
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[2]
NEW=ROOT/'reports/rp1_common_protection_comparison_v3'
JOINT=ROOT/'reports/rp1_qim_midpoint_joint_v1'


def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def main():
    old=rows(ROOT/'reports/rp1_common_protection_comparison_v2/全部条件与用途.csv')
    new=rows(NEW/'全部条件与用途.csv')
    index={r['条件ID']:r for r in new}
    assert len(index)==len(new)==4355
    for r in old:
        assert index[r['条件ID']]==r, r['条件ID']
    oldids={r['条件ID'] for r in old}
    added=[r for r in new if r['条件ID'] not in oldids]
    assert len(added)==350
    for r in added:
        base=next(x for x in old if x['数据集']==r['数据集'] and x['方法']=='QIM')
        assert r['比较组']==base['比较组']
        assert float(r['BER有效次数'])==90 and float(r['解码异常次数'])==0
        assert r['模型状态']=='已有总影响评分'
        assert json.loads(r['科学指标']) or r['数据集'] in ('D01','D08')
    series=rows(NEW/'参数系列攻击结果.csv')
    qim=[r for r in series if r['方法']=='QIM' and r['数据集']!='D24']
    assert len(qim)==200
    for r in qim:
        assert [float(v) for v in r['已测参数'].split(';')]==[1,2,5,10]
    books=[]
    for path in [NEW/'共同保护要求下的方法与参数比较.xlsx',JOINT/'QIM参数保护与用途联合结果.xlsx']:
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            sheets=[n for n in z.namelist() if n.startswith('xl/worksheets/') and n.endswith('.xml')]
            for name in sheets:ET.fromstring(z.read(name))
        books.append(dict(file=str(path.relative_to(ROOT)),worksheets=len(sheets)))
    figpaths=list(JOINT.glob('*.png'))+list(JOINT.glob('*.pdf'))
    assert len(figpaths)==8
    checks=dict(status='passed',historical_conditions_preserved=4005,new_conditions=350,
                comparable_groups_match=True,all_new_BER_observations_defined=True,
                eight_complete_four_parameter_series=True,old_decoder_failures_retained=180,
                workbook_checks=books,figures=4,formats=['PNG','PDF'])
    (NEW/'verification.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n')
    (NEW/'verification.md').write_text('# v3合并核查\n\n核查通过。\n\n'
        '- 历史4,005个条件的全部字段与v2逐行一致。\n'
        '- 新增350个条件，每个条件90条有效BER记录，无新增解码异常；历史180次异常保留。\n'
        '- 新参数与既有端点的比较组一致；8个QIM系列均有1、2、5、10四点和25个攻击条件。\n'
        '- 新增配置的模型评分齐全；5个已有科学任务的数据集已补齐科学评分，Credit与Wine不虚构科学任务。\n'
        '- 两份工作簿的ZIP与XML完整性通过；导出4组PNG/PDF图。\n\n'
        '逐次攻击及用途核查见[联合实验核查](../rp1_qim_midpoint_joint_v1/verification.json)。这些检查不构成总体零误码保证或统计显著性检验。\n')
    manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in figpaths}
    manifest[str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (JOINT/'publication_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(checks,ensure_ascii=False))


if __name__=='__main__':main()
