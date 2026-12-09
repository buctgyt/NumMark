"""Publish completed continuous-retention evidence without executing experiments."""
from pathlib import Path
import copy
import html
import json
import shutil
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'reports/rp1_three_tables_20261117_v21'
NEW = ROOT / 'reports/rp1_three_tables_20261117_v22'
EVIDENCE = ROOT / 'reports/rp1_htru2_contiguous_retention_20261117_v1'


def read(path):
    return json.loads(path.read_text())


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def tr(row):
    return '<tr>' + ''.join('<td>' + html.escape(str(v)) + '</td>' for v in row.values()) + '</tr>'


def main():
    assert not NEW.exists(), 'Existing delivery must not be overwritten'
    assert read(EVIDENCE / 'verification.json')['status'] == 'PASS'
    results = read(EVIDENCE / 'results.json')
    summaries = read(EVIDENCE / 'minimum_retention.json')
    assert len(results) == 190 and len(summaries) == 19
    for row in summaries:
        conditions = [r for r in results if r['method'] == row['method']]
        assert len(conditions) == 10
        assert {r['target_retained_percent'] for r in conditions} == set(range(10, 101, 10))
        for r in conditions:
            assert r['status'] == 'completed'
            assert r['recovery']['ber'] == r['recovery']['errors'] / r['information_bits']
            assert r['actual_retained_fraction'] == r['remaining_records'] / 3580
        assert row['minimum_tested_retained_fraction'] == min(
            r['actual_retained_fraction'] for r in conditions if r['recovery']['ber'] == 0)
    old = read(OLD / '三表内容与汇总.json')
    value = copy.deepcopy(old)
    value['version'] = 'v22'
    sheets = value['sheets']
    metric = next(r for r in sheets['主指标'] if r['指标'].startswith('P12 '))
    metric['怎样得到结果'] = '固定居中连续截取；在100%至10%的已测档位中，取BER=0的最小实际保留单元比例。'
    metric['怎样读结果'] = 'HTRU2已完成19种方法、171项新截取；越小表示本配置恢复所需片段越小。10%为最低已测档；32位与64位分组展示。'
    summary_row = {'评价部分': '连续截取恢复', '已有结果': 'HTRU2：16种修改型、3种零水印；171项新提取、19项完整数据结果复用。', '结论': '修改型最小已测保留比例为10%—100%；7种达到10%测试下边界。固定窗口结果与随机删除结果分别报告。'}
    sheets['研究结果'].append(summary_row)
    sheets['HTRU2连续截取最小保留比例'] = [
        {'算法': r['method'], '类型': r['group'], '原始信息位': r['information_bits'],
         '最小已测保留比例（%）': r['minimum_tested_retained_percent'],
         '保留记录数': r['remaining_records'],
         'BER为0的保留档位（%）': '、'.join(map(str, r['passing_levels_percent'])),
         '到达10%测试下边界': r['lower_grid_boundary_passed'], '说明': r['scope_note']}
        for r in summaries]
    sheets['HTRU2连续截取190项'] = [
        {'算法': r['method'], '原始信息位': r['information_bits'],
         '实际保留比例（%）': 100 * r['actual_retained_fraction'], '保留记录数': r['remaining_records'],
         '误码位数': r['recovery']['errors'], 'BER': r['recovery']['ber'],
         '结果来源': r['origin'], '文件': r['source']} for r in results]
    NEW.mkdir()
    dump(NEW / '三表内容与汇总.json', value)
    wb = Workbook()
    wb.remove(wb.active)
    for name, rows in sheets.items():
        ws = wb.create_sheet(name[:31])
        if not rows:
            continue
        cols = list(rows[0])
        ws.append(cols)
        for row in rows:
            ws.append([row.get(k) for k in cols])
        ws.freeze_panes = 'A2'
        ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.font = Font(bold=True)
            cell.fill = PatternFill('solid', fgColor='E7EEF7')
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = 24
    wb.save(NEW / '三张表_统一工作簿.xlsx')
    appendix = '<h2>连续截取恢复：已完成</h2><p>' + summary_row['已有结果'] + summary_row['结论'] + '</p><p><a href="../rp1_htru2_contiguous_retention_20261117_v1/HTRU2_最小可恢复数据保留比例.html">19种方法的最小保留比例与逐条件结果</a></p>'
    for path in OLD.glob('*.html'):
        text = path.read_text()
        for before, after in zip(old['sheets']['主指标'], sheets['主指标']):
            if before != after:
                text = text.replace(tr(before), tr(after))
        text = text.replace('rp1_three_tables_20261117_v21', 'rp1_three_tables_20261117_v22')
        if path.name in ['评价指标体系表.html', '实验结果汇总表.html', '交付入口.html']:
            text = text.replace('</body>', appendix + '</body>')
        assert '连续截取未开展' not in text
        (NEW / path.name).write_text(text)
    cfg = read(ROOT / 'configs/rp1/research_three_tables_v21.json')
    cfg.update(version='v22', output=str(NEW.relative_to(ROOT)), retention_protocol='configs/rp1/htru2_contiguous_retention_20261117_v1.json')
    for row in cfg['metrics']:
        if row[1].startswith('P12 '):
            row[:] = list(metric.values())
    dump(ROOT / 'configs/rp1/research_three_tables_v22.json', cfg)
    for key in old['sheets']:
        if key not in ['主指标', '研究结果']:
            assert sheets[key] == old['sheets'][key]
    assert sheets['研究结果'][:-1] == old['sheets']['研究结果']
    ptr = ROOT / 'configs/rp1/research_tables_current.json'
    (NEW / 'before').mkdir()
    shutil.copy2(ptr, NEW / 'before/research_tables_current.json')
    current = json.loads(json.dumps(read(ptr), ensure_ascii=False).replace('rp1_three_tables_20261117_v21', 'rp1_three_tables_20261117_v22'))
    current.update(version='v22', content='configs/rp1/research_three_tables_v22.json',
                   builder=str(Path(__file__).relative_to(ROOT)),
                   retention_current='configs/rp1/htru2_retention_current.json',
                   retention_report=str((EVIDENCE / 'HTRU2_最小可恢复数据保留比例.html').relative_to(ROOT)),
                   experiment_execution='三表生成器只读汇总；本轮连续截取由独立授权入口执行。')
    dump(NEW / 'verification.json', {'status': 'PASS', 'new_receiver_calls_by_publisher': 0,
         'retention_conditions': 190, 'retention_methods': 19, 'old_experiment_sheets_unchanged': True,
         'candidate_classification_metrics_added_to_registry': False})
    dump(ptr, current)
    print('Published v22: 19 methods, 190 conditions; prior experiment sheets unchanged.')


if __name__ == '__main__':
    main()
