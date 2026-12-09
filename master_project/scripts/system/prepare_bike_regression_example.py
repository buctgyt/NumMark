#!/usr/bin/env python3
"""Reproducibly derive a real CSV example; never alter the official source."""
import csv
import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'data/raw/uci_bike_sharing_275/hour.csv'
OUTPUT = ROOT / 'data/derived/system_web_examples_v1/bike_regression'


def prepare():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    columns = ['row_id', 'date', 'humidity_pct', 'temp', 'atemp', 'windspeed', 'hour_sin', 'hour_cos',
               'yr', 'holiday', 'workingday']
    columns += [f'season_{i}' for i in range(2, 5)] + [f'weekday_{i}' for i in range(1, 7)]
    columns += [f'weather_{i}' for i in range(2, 5)] + ['cnt']
    output = OUTPUT / 'bike_hourly_regression.csv'
    count = 0
    with SOURCE.open(encoding='utf-8', newline='') as src, output.open('w', encoding='utf-8', newline='') as dst:
        writer = csv.DictWriter(dst, fieldnames=columns)
        writer.writeheader()
        for r in csv.DictReader(src):
            humidity = Decimal(r['hum']) * 100
            if humidity != humidity.to_integral_value() or not 0 <= humidity <= 100:
                raise ValueError('Humidity is not losslessly representable as integer percent')
            if int(r['casual']) + int(r['registered']) != int(r['cnt']):
                raise ValueError('Unexpected source target semantics')
            row = {k: r[k] for k in ('temp', 'atemp', 'windspeed', 'yr', 'holiday', 'workingday', 'cnt')}
            row.update(row_id=r['instant'], date=r['dteday'], humidity_pct=str(int(humidity)),
                       hour_sin=format(math.sin(2 * math.pi * int(r['hr']) / 24), '.17g'),
                       hour_cos=format(math.cos(2 * math.pi * int(r['hr']) / 24), '.17g'))
            for prefix, source, values in [('season', 'season', range(2, 5)), ('weekday', 'weekday', range(1, 7)), ('weather', 'weathersit', range(2, 5))]:
                row.update({f'{prefix}_{v}': int(int(r[source]) == v) for v in values})
            writer.writerow(row)
            count += 1
    assert count == 17379, count
    features = [c for c in columns if c not in ('row_id', 'date', 'cnt')]
    provenance = {
        'title': 'UCI Bike Sharing · 小时租借数量回归',
        'source_url': 'https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset',
        'doi': '10.24432/C5W894', 'license': 'CC BY 4.0',
        'citation': 'Fanaee-T, H. (2013). Bike Sharing [Dataset]. UCI Machine Learning Repository.',
        'source_path': str(SOURCE.relative_to(ROOT)), 'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'rows': count, 'target': 'cnt', 'target_units': '小时租借数量',
        'transforms': ['hum × 100 经 Decimal 校验后无损恢复整数百分数，重命名为 humidity_pct',
                       '删除 casual 与 registered（两者之和等于 cnt），不保留 hum 的重复副本',
                       'hour 使用 sin/cos 周期编码；season、weekday、weathersit 使用去首类的独热编码',
                       '所有行保留原始顺序，row_id 与 date 仅作标识，目标 cnt 原值保留'],
        'evaluation_scope': '原始训练集 Ridge + 随机特征组留出；仅评价输入扰动，不作为未来时刻预测或跨时间泛化结果',
    }
    manifest = {'id': 'bike-regression', 'filename': output.name, 'rows': count,
                'sha256': hashlib.sha256(output.read_bytes()).hexdigest(), 'provenance': provenance,
                'preset': {'method': 'QIM', 'column': 'humidity_pct', 'strength': 1,
                    'message': '共享单车回归水印', 'repetition': 3, 'preserve_integer': True, 'bounds': [0, 100],
                    'label_column': 'cnt', 'id_column': 'row_id', 'protected_columns': [c for c in columns if c != 'humidity_pct'],
                    'task': {'id': 'numeric_ridge_regression', 'label': 'cnt', 'features': features, 'seed': 42, 'test_fraction': 0.2},
                    'batch': {'qim_strengths': [1, 2, 4, 8], 'include_lsb': True}}}
    (OUTPUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return manifest


if __name__ == '__main__':
    manifest = prepare()
    print(json.dumps({'rows': manifest['rows'], 'sha256': manifest['sha256'], 'path': str(OUTPUT)}, ensure_ascii=False))
