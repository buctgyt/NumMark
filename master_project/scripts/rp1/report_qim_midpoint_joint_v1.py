"""Verify midpoint observations and merge them without altering historical artifacts."""
from pathlib import Path
import csv
import hashlib
import itertools
import json
import math
import statistics
import sys
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.rp1 import build_protection_utility_master_v1 as master_helpers

OUT = ROOT / 'reports/rp1_qim_midpoint_joint_v1'
RUN = ROOT / 'results/rp1_qim_midpoint_joint_v1'
CFG = ROOT / 'configs/rp1/qim_midpoint_joint_v1/protocol.json'
FILES = {}


def read(p):
    p = Path(p)
    data = p.read_bytes()
    FILES[str(p.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
    return data.decode('utf-8-sig')


def js(p):
    return json.loads(read(p))


def rows(p):
    import io
    return list(csv.DictReader(io.StringIO(read(p))))


def save(name, rr):
    fields = list(dict.fromkeys(k for r in rr for k in r))
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rr)


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = js(CFG)
    adapter = js(CFG.parent/'science_adapter_addendum.json')
    assert adapter['status'] == 'passed' and len(adapter['checks']) == 12
    assert adapter['parent_protocol_sha256'] == FILES[str(CFG.relative_to(ROOT))]
    for name, h in adapter['sources'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == h
        FILES[name] = h
    for name, h in protocol['sources'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == h, name
    oldmaster = rows(ROOT/'reports/rp1_protection_utility_master_v2/results_master.csv')
    master = {r['config_id']: dict(r) for r in oldmaster}
    previous = rows(ROOT/'reports/rp1_common_attacks_v1/共同攻击与用途结果.csv')
    inventory = rows(ROOT/'reports/rp1_common_attacks_v1/当前逐配置清单.csv')
    extras = js(ROOT/'reports/rp1_common_attacks_v1/补充科学指标逐份原文.json')
    added, checks, utility_detail, attack_detail = [], [], [], []
    expected = set(itertools.product(protocol['attacks'], protocol['levels'], protocol['seeds']))
    for job in protocol['jobs']:
        cid = job['config_id']
        path = RUN/'configurations'/cid/'complete.json'
        complete = js(path)
        assert complete['status'] == 'complete' and complete['protocol_sha256'] == FILES[str(CFG.relative_to(ROOT))]
        result = js(ROOT/complete['attack_source'])
        assert result['protocol_sha256'] == complete['protocol_sha256']
        assert len(result['records']) == len(complete['utilities']) == 3
        r = master[cid]
        source = str(path.relative_to(ROOT))
        adapted = []
        usage = js(ROOT/f"results/rp1_recovery_evaluation_v1/uses/{job['dataset']}/QIM/record.json")
        for i, (a, u) in enumerate(zip(result['records'], complete['utilities'])):
            assert a['repeat'] == u['repeat'] == i
            assert a['clean']['ber'] == u['clean']['ber'] == 0
            assert a['source'] == u['product'] == job['products'][i]['path']
            assert u['product_sha256'] == job['products'][i]['sha256']
            assert u['input_sha256'] == job['input_sha256'] == r['input_sha256']
            assert {(x['attack'], x['level'], x['seed']) for x in a['observations']} == expected
            assert len(a['observations']) == 750
            assert u['task']['reference_metrics'] == usage['checks'][i]['task']['total']['reference_metrics']
            assert u['task']['scored_entries'] == usage['checks'][i]['task']['total']['scored_entries']
            for task_source in u['task_sources']:
                read(ROOT/task_source)
            for x in a['observations']:
                assert x['status'] == 'evaluated' and 0 <= x['ber'] <= 1
                attack_detail.append(dict(config_id=cid, dataset=job['dataset'], strength=job['parameter_value'], repeat=i, **x))
            adapted.append(dict(u, science={'total':u['science_total']}, task={'total':u['task']}))
            utility_detail.append(dict(config_id=cid, dataset=job['dataset'], strength=job['parameter_value'], **u))
        before_nrmse = float(r['total_NRMSE_input'])
        master_helpers.add_stats(r, adapted, source)
        assert math.isclose(before_nrmse, r['total_NRMSE_input'], rel_tol=1e-9, abs_tol=1e-12)
        master_helpers.set_task(r, [u['task'] for u in complete['utilities']], source)
        master_helpers.add_science(r, adapted, source)
        r.update(attack_status='五类共同攻击已完成', attack_matching='同一水印数据、输入及凭据',
                 attack_conditions=25, attack_observations=2250, decoder_errors=0, unsupported_planned_points=0,
                 limitations='固定输入、既有3组凭据及30个攻击种子下的条件性观察；已测离散参数，不代表连续最优或未见数据保证。',
                 sources=r['sources']+';'+source+';'+complete['attack_source'],
                 audit_notes='中间参数复用历史水印数据；与两个端点核对相同输入、索引、凭据和评分范围；未训练模型。')
        r['gap_codes'] = ';'.join(g for g in r['gap_codes'].split(';') if g not in {'G-ATTACK','G-TASK-SCORE','G-SCI-SCORE','G-STATS-SUMMARY'})
        template = next(x for x in previous if x['配置ID'] == job['parent_job']['config_id'])
        for attack in protocol['attacks']:
            for level in protocol['levels']:
                obs = [x for a in result['records'] for x in a['observations'] if x['attack']==attack and x['level']==level]
                assert len(obs) == 90
                values = [x['ber'] for x in obs]
                q = dict(template, 配置ID=cid, 参数=r['parameter_summary'], 攻击代码=attack,
                         攻击={'delete':'删除','update':'更新','replace':'替换','zero':'置零','multifaceted':'混合'}[attack],
                         强度百分比=level, 凭据数=3, 每份攻击种子数=30, 观测数=90,
                         BER均值=statistics.mean(values), BER最小=min(values), BER最大=max(values),
                         BER有效次数=90, 解码异常次数=0, 无攻击凭据数=3,
                         输入总NRMSE=r['total_NRMSE_input'], 模型指标=r['ML_metric'], 模型变化均值=r['ML_change_mean'],
                         模型状态=r['ML_status'], 科学总影响=r['science_summary'],
                         来源=complete['attack_source'], 配置完成状态='已完成',
                         CRC核验次数=sum(x.get('crc') is not None for x in obs), CRC失败次数=sum(x.get('crc') is False for x in obs),
                         后续补齐的科学总影响='', 补充科学结果来源='')
                added.append(q)
                if level == 50:
                    r[attack+'50_BER_mean'] = statistics.mean(values)
            inv = next(x for x in inventory if x['配置ID']==cid and x['攻击代码']==attack)
            inv.update(当前状态='已有', 当前已有强度百分比='10,30,50,70,90', 当前完整任务观测数=450,
                       本轮范围='是', 本轮任务完成='1/1', 当前说明='QIM中间参数联合补测完成；25条件各90观察，配对用途评分已补齐。',
                       结果来源=complete['attack_source'])
        checks.append(dict(config_id=cid, exact_input_and_credentials=True, matched_task_scope=True,
                           original_NRMSE_reproduced=True, utilities=3, attack_conditions=25,
                           attack_observations=2250, decoder_errors=0, clean_BER=0))
    assert len(added) == 350 and len(attack_detail) == 31500 and len(utility_detail) == 42
    assert all(c['passed'] for c in master_helpers.CHECKS)
    combined = previous+added
    assert len({(r['配置ID'],r['输入哈希'],r['攻击代码'],int(r['强度百分比'])) for r in combined}) == len(combined)
    save('results_master.csv', list(master.values()))
    save('共同攻击与用途结果.csv', combined)
    save('新增共同攻击与用途结果.csv', added)
    save('当前逐配置清单.csv', inventory)
    save('逐次攻击结果.csv', attack_detail)
    save('statistics_total_by_field.csv', master_helpers.STATS)
    save('science_total_details.csv', master_helpers.SCIENCE)
    dump('逐份用途结果.json', utility_detail)
    prior = js(ROOT/'configs/rp1/common_attacks_v1/protocol.json')
    dump('联合分析协议.json', dict(prior, jobs=prior['jobs']+protocol['jobs'],
         analysis_addendum=str(CFG.relative_to(ROOT)), note='Analysis manifest only; original execution protocol is immutable.'))
    # A compact, complete QIM four-point table, including historical OISST.
    curve = []
    for r in combined:
        cid = r['配置ID']; m = master[cid]
        if m['method'] != 'QIM' or m['dataset']=='D24':
            continue
        science = json.loads(r['科学总影响'] or '[]')
        if cid in extras:
            templates = json.loads(next(x['science_summary'] for x in master.values() if x['dataset']==m['dataset'] and x['method']=='QIM' and x['parameter_value']=='1.0'))
            for t in templates:
                vv=[]
                for e in extras[cid]:
                    v=e['science_total']
                    for part in t['path'].removeprefix('science.').split('.'): v=v[part]
                    vv.append(v)
                science.append(dict(t,mean=statistics.mean(vv),minimum=min(vv),maximum=max(vv)))
        curve.append(dict(数据集=m['dataset_name'],数据集编号=m['dataset'],配置ID=cid,strength=float(m['parameter_value']),
                          攻击=r['攻击'],攻击代码=r['攻击代码'],强度百分比=int(r['强度百分比']),
                          BER均值百分比=100*float(r['BER均值']),BER最大百分比=100*float(r['BER最大']),
                          解码异常次数=int(r['解码异常次数']),观测数=int(r['观测数']),总NRMSE=float(r['输入总NRMSE']),
                          模型指标=m['ML_metric'],模型变化均值=m['ML_change_mean'],科学指标=json.dumps(science,ensure_ascii=False),
                          满足本批完整恢复=(float(r['BER最大'])==0 and int(r['解码异常次数'])==0 and int(r['BER有效次数'])==int(r['观测数'])),来源=r['来源']))
    curve.sort(key=lambda x:(x['数据集编号'],x['攻击代码'],x['强度百分比'],x['strength']))
    assert len(curve)==800
    save('QIM四参数联合结果.csv',curve)
    grouped=defaultdict(list)
    for r in curve: grouped[r['数据集'],r['攻击代码'],r['强度百分比']].append(r)
    candidates=[]
    for (did,attack,level),rr in grouped.items():
        assert [r['strength'] for r in rr]==[1.,2.,5.,10.]
        for tau in (0,1,5,10):
            valid=[r for r in rr if r['BER均值百分比']<=tau and r['解码异常次数']==0]
            candidates.append(dict(数据集=did,攻击=rr[0]['攻击'],强度百分比=level,平均BER上限百分比=tau,
                                  满足要求的已测参数=';'.join(str(r['strength']) for r in valid) or '无',
                                  最小满足参数=valid[0]['strength'] if valid else '',
                                  判定范围='固定输入的已测参数；非连续最小值，非未见输入保证'))
    save('保护要求下的已测参数.csv',candidates)
    from scripts.rp1 import analyze_results_systematically_v1 as excel
    excel.OUT=OUT
    excel.make_workbook([('QIM四参数联合结果',curve),('保护要求下的已测参数',candidates),
                         ('全量配置用途总表',list(master.values())),('全部条件与用途',combined),
                         ('新增条件与用途',added)])
    (OUT/'三张系统分析表.xlsx').replace(OUT/'QIM参数保护与用途联合结果.xlsx')
    dump('verification.json',dict(status='passed',checks=checks,helper_checks=master_helpers.CHECKS,
         new_attack_observations=31500,new_conditions=350,new_utility_evaluations=42,
         total_conditions=len(combined),total_master_rows=len(master),qim_four_point_conditions=800,
         existing_artifacts_preserved=True,new_embeddings=0,new_training=0,overall_ranking=False))
    FILES[str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    dump('source_manifest.json',FILES)
    print('VERIFIED',len(checks),'configs,',len(attack_detail),'attacks,',len(curve),'four-point conditions')


if __name__=='__main__':
    main()
