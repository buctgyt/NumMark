"""Analyze completed, frozen extensions without new attacks or parameter selection."""
from pathlib import Path
import csv
import json
import hashlib
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'reports/rp1_extension_status_v1'
OUT = ROOT / 'reports/rp1_extension_analysis_v1'


def read(name):
    return list(csv.DictReader((SRC / name).open(encoding='utf-8-sig')))


def write(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def group(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return groups.values()


def total(rows, key):
    return sum(int(r[key]) for r in rows)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    assert json.loads((SRC / 'status.json').read_text())['status'] == 'complete'
    sources = json.loads((SRC / 'source_manifest.json').read_text())
    assert all(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h for p, h in sources.items())
    msg = read('消息型保护与用途.csv')
    pres = read('存在性检测结果.csv')
    zero = read('零水印攻击结果.csv')
    assert (len(msg), len(pres), len(zero)) == (276, 405, 972)
    assert total(msg, 'observations') == 8280
    assert total(pres, 'positive_trials') == 4050
    assert total(pres, 'wrong_key_trials') == 23895
    assert total(zero, 'trials') == 9720
    assert total(zero, 'effective_trials') == 7962
    # Full message panel, preserving every condition and total-utility column.
    messages = []
    for r in msg:
        messages.append(dict(r, attack_scope='fixed signed amplitude; not general random noise',
                             mean_BER_percent=100 * float(r['mean_BER'])))
    write('消息型条件比较.csv', messages)

    presence = []
    for rr in group(pres, ['config_id', 'level_percent']):
        r = rr[0]
        assert len(rr) == 3 and len({x['input_sha256'] for x in rr}) == 1
        item = {k: r[k] for k in ['config_id', 'dataset', 'dataset_name', 'method', 'level_percent',
                                 'input_sha256', 'indices_sha256', 'shape', 'original_required',
                                 'total_NRMSE', 'ML_metric', 'ML_change', 'science_summary', 'source']}
        tp, fp = total(rr, 'TP'), total(rr, 'FP')
        item.update(clean_detected_products=sum(x['clean_detected'] == 'True' for x in rr),
                    unmarked_accepted_products=sum(x['unmarked_accepted'] == 'True' for x in rr),
                    positive_trials=total(rr, 'positive_trials'), TP=tp, TPR=tp / total(rr, 'positive_trials'),
                    wrong_key_trials=total(rr, 'wrong_key_trials'), FP=fp, FPR=fp / total(rr, 'wrong_key_valid'),
                    max_product_FPR_upper95=max(float(x['FPR_upper95']) for x in rr),
                    mean_product_AUC=sum(float(x['ROC_AUC']) for x in rr) / 3,
                    detector_errors=total(rr, 'detector_errors'),
                    all_products_clean_and_upper95_le_5pct=all(
                        x['clean_detected'] == 'True' and x['unmarked_accepted'] == 'False'
                        and float(x['FPR_upper95']) <= .05 and x['detector_errors'] == '0' for x in rr),
                    scope='3 fixed products; separate per-product bounds, not a simultaneous confidence statement')
        presence.append(item)
    write('存在性检测条件比较.csv', presence)

    zeros = []
    for rr in group(zero, ['config_id', 'input_sha256', 'ids_sha256', 'shape', 'attack', 'level_percent']):
        r = rr[0]
        item = {k: r[k] for k in ['config_id', 'dataset', 'dataset_name', 'method', 'purpose',
                                  'input_sha256', 'ids_sha256', 'shape', 'attack', 'level_percent']}
        n = total(rr, 'effective_trials')
        item.update(certificates=len(rr), trials=total(rr, 'trials'), effective_trials=n,
                    accepted=total(rr, 'accepted'), rejected=total(rr, 'rejected'),
                    source_acceptance=total(rr, 'accepted') / n if n else '',
                    tamper_detection=total(rr, 'rejected') / n if n else '',
                    clean_accepted_certificates=sum(x['clean_accepted'] == 'True' for x in rr),
                    different_content_accepted_certificates=sum(x['different_content_accepted'] == 'True' for x in rr),
                    clean_wrong_key_trials=total(rr, 'clean_wrong_key_trials'),
                    clean_wrong_key_accepted=total(rr, 'clean_wrong_key_accepted'),
                    attack_wrong_key_trials=total(rr, 'wrong_key_trials'),
                    attack_wrong_key_accepted=total(rr, 'wrong_key_accepted'),
                    verification_errors=total(rr, 'verification_errors'),
                    sources=';'.join(x['source'] for x in rr),
                    scope='Same registered input only; clean controls repeat across attack rows; do not sum them across conditions')
        zeros.append(item)
    write('零水印分输入比较.csv', zeros)

    timings = []
    for file in sorted((ROOT / 'results/rp1_presence_attack_extension_v1').glob('*/complete.json')):
        r = json.loads(file.read_text())
        count = sum(len(x['attacks']) + len(x['nulls']) + 2 for x in r['records'])
        assert count == 627
        timings.append(dict(config_id=r['config_id'], dataset=r['dataset'], method=r['method'],
                            shape=json.dumps(r['records'][0]['shape']), detector_calls=count,
                            job_seconds=r['seconds'], job_minutes=r['seconds'] / 60,
                            scope='Whole job including loading, attack generation, conversion and detection; not isolated detector latency'))
    write('存在性检测任务耗时.csv', timings)

    verification = dict(status='passed', original_sources_hash_checked=len(sources),
                        rows=dict(message=len(messages), presence=len(presence), zero=len(zeros), timing=len(timings)),
                        observations=dict(message=8280, presence_positive=4050, presence_wrong_key=23895,
                                          zero_planned=9720, zero_effective=7962),
                        errors=dict(message=total(msg, 'decoder_errors'), presence=total(pres, 'detector_errors'),
                                    zero_effective=total(zero, 'verification_errors')),
                        new_experiments=0, limitations='Fixed-amplitude periodicity requires separate control before general noise claims.')
    (OUT / 'verification.json').write_text(json.dumps(verification, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(verification, ensure_ascii=False))


if __name__ == '__main__':
    main()
