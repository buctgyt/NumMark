"""Inspect downloaded public files and freeze row partitions. Never fit a model."""
from pathlib import Path
from collections import Counter, defaultdict
from bisect import bisect_left
import csv
import hashlib
import io
import json
import math
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_task_protocol_audit_20261114_v2/审查证据/新增数据集'
SEED = 20261114


def digest(data):
    return hashlib.sha256(data).hexdigest()


def group_key(values):
    return digest('|'.join(float(v).hex() for v in values).encode('ascii'))


def save_manifest(name, rows):
    path = OUT / name
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return {'file': name, 'sha256': digest(path.read_bytes()), 'rows': len(rows)}


def split_groups(groups, label):
    ordered = sorted(groups, key=lambda g: digest(f'{SEED}|{label}|{g}'.encode('ascii')))
    prefix = [0]
    for g in ordered:
        prefix.append(prefix[-1] + len(groups[g]))
    n, size = prefix[-1], len(ordered)
    assert size >= 3
    near = bisect_left(prefix, 4*n/5)
    candidates = []
    for i in range(1, size-1):
        for j in {max(i+1, min(size-1, near)), max(i+1, min(size-1, near-1))}:
            candidates.append((abs(5*prefix[i]-3*n)+abs(5*prefix[j]-4*n), i, j))
    _, i, j = min(candidates)
    return {g: 'train' if k < i else 'dev' if k < j else 'test' for k, g in enumerate(ordered)}


def main():
    downloads = json.loads((OUT / 'downloads.json').read_text())
    for item in downloads:
        assert digest((OUT / item['file']).read_bytes()) == item['sha256']
    with zipfile.ZipFile(OUT / 'htru2.zip') as z:
        raw = z.read('HTRU_2.csv')
        rows = list(csv.reader(io.StringIO(raw.decode(), newline='')))
        arff = z.read('HTRU_2.arff').decode().splitlines()
        arff_rows = list(csv.reader(arff[arff.index('@data')+1:]))
        assert rows == arff_rows and len(rows) == 17898
        groups, labels = defaultdict(list), defaultdict(set)
        for i, row in enumerate(rows, 1):
            assert len(row) == 9 and row[-1] in ('0', '1')
            values = list(map(float, row[:-1]))
            assert all(map(math.isfinite, values))
            key = group_key(values)
            groups[key].append(i)
            labels[key].add(row[-1])
        assert all(len(v) == 1 for v in labels.values())
        assignment = {}
        for label in ['0', '1']:
            assignment.update(split_groups({g:v for g,v in groups.items() if labels[g] == {label}}, label))
        manifest = [{'source_row': i, 'split': assignment[group_key(r[:-1])], 'label': r[-1],
                     'group_key': group_key(r[:-1])} for i, r in enumerate(rows, 1)]
        counts = {s: dict(sorted(Counter(r['label'] for r in manifest if r['split'] == s).items())) for s in ['train','dev','test']}
        assert all(set(v) == {'0','1'} for v in counts.values())
        htru = {'rows': len(rows), 'features': 8, 'labels': dict(Counter(r[-1] for r in rows)),
                'csv_sha256': digest(raw), 'nonfinite': 0, 'duplicate_extra_rows': len(rows)-len(groups),
                'conflicting_groups': 0, 'csv_arff_identical_values': True,
                'arff_attributes': [s.split()[1] for s in arff if s.startswith('@attribute')],
                'partition_counts': counts, 'manifest': save_manifest('htru2_split.csv', manifest)}
    batches, gas_manifest, gas_groups = [], [], defaultdict(list)
    with zipfile.ZipFile(OUT / 'gas224.zip') as z:
        for batch in range(1,11):
            name = f'Dataset/batch{batch}.dat'
            data = z.read(name)
            lines = data.decode().splitlines()
            counts = Counter()
            split = 'train' if batch <= 5 else 'dev' if batch == 6 else 'test'
            for line_number, line in enumerate(lines,1):
                tokens = line.split()
                assert tokens[0] in {'1','2','3','4','5','6'}
                pairs = [s.split(':') for s in tokens[1:]]
                assert [int(k) for k,v in pairs] == list(range(1,129))
                values = [float(v) for k,v in pairs]
                assert all(map(math.isfinite,values))
                key = group_key(values)
                counts[tokens[0]] += 1
                gas_groups[key].append((batch, line_number, tokens[0]))
                gas_manifest.append({'batch':batch,'source_row':line_number,'split':split,'label':tokens[0],'group_key':key})
            batches.append({'batch':batch,'rows':len(lines),'class_counts':dict(sorted(counts.items())),
                            'nonfinite':0,'sha256':digest(data),'member':name,'split':split})
    assert len(gas_manifest) == 13910
    duplicate_groups = [v for v in gas_groups.values() if len(v)>1]
    assert not duplicate_groups, 'Review duplicates before freezing chronological partition'
    counts = {s:dict(sorted(Counter(r['label'] for r in gas_manifest if r['split']==s).items())) for s in ['train','dev','test']}
    assert all(set(c)=={'1','2','3','4','5','6'} for c in counts.values())
    assert all(set(b['class_counts'])=={'1','2','3','4','5','6'} for b in batches if b['split']=='test')
    gas = {'batches':batches,'rows':13910,'features':128,'duplicate_extra_rows':0,'conflicting_groups':0,
           'cross_batch_duplicate_groups':0,'partition_counts':counts,'manifest':save_manifest('gas224_split.csv',gas_manifest)}
    result = {'scope':'文件核查与一次固定划分；未训练、未预测、未嵌入水印',
              'experiments_run':False,'raw_baselines_run':False,'seed':SEED,'downloads':downloads,
              'htru2':htru,'gas_drift':gas}
    (OUT/'file_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:result[k]['partition_counts'] for k in ['htru2','gas_drift']},ensure_ascii=False))


if __name__ == '__main__':
    main()
