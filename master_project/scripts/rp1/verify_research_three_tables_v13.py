"""Verify saved predictions/masks, unchanged scores and generated exports without inference."""
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlparse, unquote
import csv
import hashlib
import json
import math
import re
import numpy as np
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_three_tables_20261115_v13'
checks = 0
extra = {}

def check(ok, label):
    global checks
    checks += 1
    if not ok:
        raise AssertionError(label)

def read(p): return json.loads(p.read_text())
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def protected(p):
    extra[str(p.relative_to(ROOT))] = digest(p)
    return p
def close(a, b): return math.isclose(a, b, abs_tol=1e-10)

manifest = read(OUT / 'source_manifest.json')
for p, h in manifest['files'].items(): check(digest(ROOT / p) == h, 'unchanged ' + p)
d = read(OUT / '用途判定明细.json')
content = read(OUT / '三表内容与汇总.json')
check(len(d['classification']) == 579, '579 version-specific classification records')
oldrows = list(csv.DictReader((ROOT / 'reports/rp1_three_tables_20261115_v12/正式分类评分明细.csv').open(encoding='utf-8-sig')))
old = {(r['来源'], r['模型']): r for r in oldrows}
check(len(old) == 576, '576 historical keys')
seen = set()
base = {}
for ds, folder in [('Dry Bean', 'dry_bean'), ('HTRU2', 'htru2')]:
    with np.load(ROOT / f'reports/rp1_k1_baselines_20261114/{folder}/data/test.npz') as a:
        base[ds] = {k: a[k].copy() for k in ['y', 'row_id']}
for r in d['classification']:
    key = r['来源'], r['模型']
    check(key not in seen, 'unique condition/model')
    seen.add(key)
    with (ROOT / r['逐样本证据']).open() as f: pp = list(csv.DictReader(f))
    col = 'watermarked_prediction' if r['实现版本'] == 'Farfoura-rowwise64-v2' else 'candidate_prediction'
    y = np.array([int(x['true_code']) for x in pp])
    a = np.array([int(x['original_prediction']) for x in pp])
    b = np.array([int(x[col]) for x in pp])
    ids = np.array([x['row_id'] for x in pp])
    check(np.array_equal(y, base[r['数据集']]['y']), 'truth alignment')
    check(np.array_equal(ids, base[r['数据集']]['row_id']), 'identity alignment')
    check(len(set(ids)) == len(ids) == r['评价样本数'], 'no missing or duplicate evaluations')
    changed = int(np.count_nonzero(a != b))
    check(changed == r['分类标签改变数'], 'exact integer label changes')
    check(close(changed / len(y) * 100, r['U08类别改变率（%）']), 'change percent')
    check(r['分类决策保持'] == ('满足指定保持要求' if changed == 0 else '发生变化'), 'decision rule')
    source = read(ROOT / r['来源'])
    s = next(s for s in source.get('watermark_results', source.get('results', [])) if s['family'] == r['模型'])
    nclass = len(s['metrics']['class_order'])
    cms = []
    for pred in [a, b]:
        cm = np.zeros((nclass, nclass), dtype=int)
        check(np.all((pred >= 0) & (pred < nclass)), 'valid class codes')
        np.add.at(cm, (y, pred), 1)
        cms.append(cm)
    check(cms[1].tolist() == s['metrics']['confusion_matrix'], 'saved confusion matrix')
    f1 = []
    for cm in cms:
        den = cm.sum(axis=0) + cm.sum(axis=1)
        vals = np.divide(2 * np.diag(cm), den, out=np.zeros(nclass), where=den != 0)
        f1.append(float(vals.mean()))
    check(close(f1[1], s['metrics']['macro_f1']), 'saved macro F1')
    check(close(100 * (f1[0] - f1[1]), r['宏F1下降（百分点）']), 'unchanged F1 calculation')
    check(close(r['宏F1下降（百分点）'], s['macro_f1_drop_pp']), 'unchanged source score')
    if key in old:
        check(close(r['宏F1下降（百分点）'], float(old[key]['宏F1下降（百分点）'])), 'v12 score retained')
    else:
        check(r['实现版本'] == 'Farfoura-rowwise64-v2', 'only new-version Farfoura appended')
check(set(old) <= seen, 'all historical records retained')
check(sum(r['分类标签改变数'] == 0 for r in d['classification']) == 270, '270 exact matches')

MROOT = ROOT / 'reports/rp1_k4_mhw_20261115_v1'
regions = {r['name']: r['id'] for r in read(ROOT / 'configs/rp1/k4_mhw_domain_v1.json')['regions']}
baseline = {}
for name, region in regions.items():
    # Read saved membership masks only; never call the marineHeatWaves program.
    with np.load(protected(MROOT / 'baseline' / region / 'arrays.npz')) as z:
        mask = z['membership'].copy()
    with np.load(protected(MROOT / 'inputs' / region / 'arrays.npz')) as z:
        score = z['score'].copy()
    baseline[name] = mask[score], score
for r in d['mhw']:
    saved = read(ROOT / r['来源'])
    if r['热浪日识别保持'] == '不纳入用途':
        check(saved['utility'] is None and saved['recovery']['ber'] > 0, 'excluded MHW unchanged')
        continue
    with np.load(protected((ROOT / r['来源']).parent / 'utility' / 'arrays.npz')) as z:
        wm = z['membership'][baseline[r['区域']][1]]
    ref = baseline[r['区域']][0]
    check(wm.shape == ref.shape, 'MHW same score domain')
    n = int(np.count_nonzero(wm != ref))
    check(n == r['改变格点日数'] == saved['utility']['changed_grid_days'], 'MHW saved mask integer changes')
    check(ref.size == r['评价格点日数'], 'MHW denominator')
    check(close(100 * n / ref.size, r['U08热浪成员格点日改变率（%）']), 'MHW percent')
    check(r['热浪日识别保持'] == ('满足指定保持要求' if n == 0 else '发生变化'), 'MHW strict rule')
check(len(d['mhw']) == 96, '96 protection conditions')
check(sum(r['热浪日识别保持'] == '发生变化' for r in d['mhw']) == 88, '88 MHW changed')
check(sum(r['三个模型均保持'] == '是' for r in d['htru2_current']) == 5, 'five current HTRU2 configurations')
check(len(content['sheets']['主指标']) == 15 and len(content['sheets']['补充指标']) == 4, 'no additional metrics')
v12 = read(ROOT / 'reports/rp1_three_tables_20261115_v12/三表内容与汇总.json')
for name, expected in [('预测用途原分数', v12['electricity_watermark']), ('重建用途原分数', v12['sst_reconstruction']['summary']), ('零水印原证据', v12['zero'])]:
    check(content['sheets'][name] == expected, 'continuous/zero evidence unchanged')

wb = load_workbook(OUT / '三张表_统一工作簿.xlsx', data_only=True, read_only=True)
for name, rr in content['sheets'].items():
    values = list(wb[name].values)
    with (OUT / (name + '.csv')).open(encoding='utf-8-sig') as f: cc = list(csv.DictReader(f))
    check(list(values[0]) == list(rr[0]) and len(values) == len(rr) + 1 == len(cc) + 1, 'export schema and length')
    for i, r in enumerate(rr):
        for j, (k, v) in enumerate(r.items()):
            x = values[i + 1][j]
            check(x is not None and str(x).strip(), 'no empty cells')
            check(close(x, v) if isinstance(v, (int, float)) else x == v, 'Excel agrees')
            check(cc[i][k] == str(v), 'CSV agrees')
wb.close()

class Links(HTMLParser):
    def __init__(self): super().__init__(); self.urls = []
    def handle_starttag(self, tag, attrs): self.urls.extend(v for k, v in attrs if k in ['href', 'src'])

links = 0
for path in OUT.glob('*.html'):
    text = path.read_text()
    parsed = Links(); parsed.feed(text)
    for url in parsed.urls + re.findall(r"url\(['\"]?([^)'\"]+)", text):
        u = urlparse(url)
        if u.scheme or not u.path: continue
        check((path.parent / unquote(u.path)).resolve().exists(), 'valid local link ' + url)
        links += 1
for p, h in {**manifest['files'], **extra}.items(): check(digest(ROOT / p) == h, 'final source unchanged ' + p)
result = {'status': 'PASS', 'checks': checks, 'local_links': links, 'source_files': len(manifest['files']),
          'additional_mask_sources': extra, 'classification_records': 579, 'classification_unchanged': 270,
          'classification_changed': 309, 'mhw_scored': 88, 'mhw_unchanged': 0, 'mhw_excluded': 8,
          'new_experiments': 0, 'new_training': 0, 'new_predictions': 0,
          'operation': 'recount saved labels and membership masks; check unchanged scores and exports'}
(OUT / 'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({k: v for k, v in result.items() if k != 'additional_mask_sources'}, ensure_ascii=False, indent=2))
