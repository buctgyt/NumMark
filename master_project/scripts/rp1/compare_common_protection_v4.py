"""Read-only v4 reanalysis including verified utility completion and AK parameter observations.
Derived from compare_common_protection_v2.py; statistical rules are unchanged.

No watermark, attack, training or inference implementation is imported.
All screening thresholds are descriptive scenarios, not acceptance standards.
"""
from pathlib import Path
import csv
import hashlib
import itertools
import json
import math
import statistics
import sys
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'reports/rp1_common_protection_comparison_v4'
MANIFEST = {}
CACHE = {}
TABLES = {}
THRESHOLDS = [0, .01, .05, .10]
LEVELS = [10, 30, 50, 70, 90]
ATTACKS = dict(delete='删除', update='更新', replace='替换', zero='置零', multifaceted='混合')


def read(path):
    p = ROOT / path
    if str(p) not in CACHE:
        b = p.read_bytes()
        MANIFEST[str(p.relative_to(ROOT))] = hashlib.sha256(b).hexdigest()
        CACHE[str(p)] = b.decode('utf-8-sig')
    return CACHE[str(p)]


def js(p):
    return json.loads(read(p))


def rows(p):
    import io
    return list(csv.DictReader(io.StringIO(read(p))))


def pack(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def tag(x):
    return hashlib.sha256(pack(x).encode()).hexdigest()[:12]


def num(x):
    return float(x) if x not in ('', None) else None


def table(name, rr):
    assert rr, name
    fields = list(dict.fromkeys(k for r in rr for k in r))
    rr = [{k: r.get(k, '') for k in fields} for r in rr]
    TABLES[name] = rr
    with (OUT / (name + '.csv')).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rr)


def ident(r):
    return (r['配置ID'], r['输入哈希'], r['ID哈希'], pack(json.loads(r['输入形状'])))


def science(r, extra, master):
    """Use the existing, named scientific metrics; never compare arbitrary scalars."""
    result = json.loads(r['科学总影响'] or '[]')
    if r['配置ID'] in extra:
        # Match exact paths and definitions to the low-strength configuration.
        templates = next((json.loads(m['science_summary']) for m in master.values()
                          if m['dataset'] == r['数据集'] and m['method'] == r['方法']
                          and m['science_summary'] and m['parameter_value'] == '1.0'), [])
        for t in templates:
            vv = []
            for u in extra[r['配置ID']]:
                v = u['science_total']
                for part in t['path'].removeprefix('science.').split('.'):
                    v = v[part]
                vv.append(float(v))
            result.append(dict(t, mean=statistics.mean(vv), minimum=min(vv), maximum=max(vv), n=len(vv)))
    keys = [x['metric'] for x in result]
    assert len(keys) == len(set(keys)), r['配置ID']
    return result


def cost(r, sci):
    out = {}
    if num(r['输入总NRMSE']) is not None:
        out['NRMSE'] = num(r['输入总NRMSE'])
    if num(r['模型变化均值']) is not None:
        # Signed values remain in every output; don't reward favorable score noise.
        out['模型:' + r['模型指标']] = max(0, num(r['模型变化均值']))
    for s in sci:
        value = s['mean']
        if s['metric'] in ['Top20平均重合率', '表达排序相关']:
            value = 1 - value
        out['科学:' + s['metric'] + ':' + s.get('unit', '')] = value
    return out


def compare(a, b):
    if set(a) != set(b):
        return '指标不齐，不能比较全部用途'
    lt = any(a[k] < b[k] - 1e-12 for k in a)
    gt = any(a[k] > b[k] + 1e-12 for k in a)
    return ('各有取舍' if lt and gt else 'A各项不高且至少一项更低' if lt
            else 'B各项不高且至少一项更低' if gt else '已测用途代价相同')


def message_pass(r, tau):
    return (r['无攻击通过'] and num(r['BER均值']) is not None and num(r['BER均值']) <= tau
            and num(r['解码异常次数']) == 0 and num(r['BER有效次数']) == num(r['观测数']))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = rows('reports/rp1_nonqim_joint_v1/共同攻击与用途结果.csv')
    master = {x['config_id']: x for x in rows('reports/rp1_nonqim_joint_v1/results_master.csv')}
    inventory = rows('reports/rp1_nonqim_joint_v1/当前逐配置清单.csv')
    series = rows('reports/rp1_systematic_analysis_v2/参数变化结果表.csv')
    extra = js('reports/rp1_common_attacks_v1/补充科学指标逐份原文.json')
    protocol = js('reports/rp1_nonqim_joint_v1/联合分析协议.json')
    previous_verification = js('reports/rp1_nonqim_joint_v1/verification.json')
    assert previous_verification['status'] == 'passed'
    jobs = {j['config_id']: j for j in protocol['jobs'] if j['kind'] == 'message'}
    assert len(raw) == 4505
    groups, metadata, normalized = defaultdict(dict), {}, []
    clean_negative_cache = {}

    for original in raw:
        r = dict(original)
        cid = r['配置ID']; m = master[cid]; uid = ident(r)
        if m['parameter'] and m['parameter_value']:
            r['参数'] = m['parameter'] + '=' + m['parameter_value'] + '（执行参数；完整封装参数见原始总表）'
        if uid not in metadata:
            sci = science(r, extra, master)
            key = [r['数据集'], r['任务'], r['输入哈希'], pack(json.loads(r['输入形状'])), r['消息位数'], r['原始数据依赖']]
            original_scope = {}
            if r['功能'] == 'message':
                use = ROOT / f"results/rp1_recovery_evaluation_v1/uses/{r['数据集']}/{r['方法']}/record.json"
                u = js(use) if use.exists() else {}
                if u.get('input_sha256') != r['输入哈希']:
                    u = {}
                if not r['原始数据依赖'] and isinstance(u.get('original_required'), bool):
                    key[5] = str(u['original_required'])
                # Export is an explicit comparison condition, not a separate effect studied.
                key += [m['export_policy']]
                if u:
                    checks = u['checks']
                    signatures = [{k: c['distortion'][k] for k in ['field_names', 'training_std']} for c in checks]
                    assert len({pack(s) for s in signatures}) == 1
                    original_scope = dict(indices=tag(u['input_indices']), fields=signatures[0],
                                          task_reference=checks[0]['task']['total'].get('reference_metrics'),
                                          scored_entries=checks[0]['task']['total'].get('scored_entries'))
                    key += [original_scope]
                else:
                    # Keep unknown scope separate instead of treating missing as matched.
                    key += ['未核对评分与字段范围', cid]
                clean = num(m['clean_BER_max']) == 0 and num(m['repeat_count']) == 3
                negfalse = negn = unmarked = ''
                initial_error = ''
            else:
                key += [r['ID哈希']]
                clean = num(r['无攻击接受数']) == num(r['无攻击凭据数']) and num(r['无攻击凭据数']) > 0
                negfalse, negn, unmarked, initial_error = 0, 0, 0, 0
                # This is per registered input, not aggregate config-level counts.
                source_records = set()
                for source in r['来源'].split(';'):
                    comp = js(source)
                    source_records.update(x['source'] for x in comp['records'])
                for source in sorted(source_records):
                    if source not in clean_negative_cache:
                        q = js(source)
                        if r['功能'] == 'presence':
                            v = q.get('detection_validation', q.get('validation', {}))
                            values = (v.get('false_families', v.get('wrong_family_false_count')), v.get('families', v.get('wrong_family_count')), int(v.get('unmarked_correct_key_accepted', v.get('unmarked_accepted', False))), 0)
                        else:
                            nn = q.get('null_trials', [])
                            if not nn and 'outcomes' in q:
                                nn = [dict(x, wrong_key_accepted=x.get('accepted')) for x in q['outcomes'] if x.get('case')=='wrong_key']
                            threshold = q.get('threshold', q.get('validation', {}).get('threshold'))
                            if nn and threshold is not None:
                                nn = [dict(x, wrong_key_accepted=x.get('wrong_key_accepted',
                                      x['wrong_key_score'] >= threshold if x.get('wrong_key_score') is not None else None)) for x in nn]
                            if not nn and q.get('nulls'):
                                nn = [dict(x, wrong_key_accepted=x['score'] >= threshold) for x in q['nulls'].get('self', {}).get('trials', []) if x.get('kind')=='wrong_key']
                            valid = [x for x in nn if isinstance(x.get('wrong_key_accepted'), bool)]
                            values = (sum(x['wrong_key_accepted'] for x in valid), len(valid), 0, len(nn)-len(valid))
                            if not nn and q.get('wrong_key'):
                                values = (q['wrong_key']['false_accepts'], q['wrong_key']['wrong_keys'], 0, 0)
                        clean_negative_cache[source] = values
                    a, b, c, d = clean_negative_cache[source]
                    negfalse += a; negn += b; unmarked += c; initial_error += d
                # Presence scoring is checked within its native batch, separate from message tasks.
                key += [m['ML_metric'], m['ML_scoring_scope'], m['ML_baseline_mean']]
            gid = 'C2-' + tag(key)
            metadata[uid] = dict(比较组=gid, 配置输入ID='I-' + tag(uid), 无攻击通过=clean,
                无攻击错误密钥误报次数=negfalse, 无攻击错误密钥试验数=negn,
                无攻击错误密钥异常次数=initial_error, 无水印正确密钥接受数=unmarked,
                科学指标=pack(sci), 用途成本向量=pack(cost(r, sci)), 导出条件=m['export_policy'],
                评分范围=pack(original_scope), 科学状态='已补齐' if cid in extra else m['science_status'],
                配置来源=m['origin'], 无攻击BER最大=m['clean_BER_max'])
            metadata[uid]['比较用原始数据依赖'] = key[5]
        r.update(metadata[uid]); r['条件ID'] = 'A-' + tag([uid, r['攻击代码'], r['强度百分比']])
        normalized.append(r)
        groups[r['比较组']][r['配置输入ID']] = r
    table('全部条件与用途', normalized)
    assert len({r['条件ID'] for r in normalized}) == len(normalized)
    normalized_by_id = {r['条件ID']: r for r in normalized}

    audit = []
    for group, uu in sorted(groups.items()):
        for r in uu.values():
            audit.append({k: r[k] for k in ['比较组','配置输入ID','数据集','名称','配置ID','方法','功能','任务','参数','输入哈希','ID哈希','输入形状','消息位数','原始数据依赖','比较用原始数据依赖','导出条件','评分范围','无攻击通过','无攻击BER最大','无攻击接受数','无攻击凭据数','无攻击错误密钥误报次数','无攻击错误密钥试验数','无水印正确密钥接受数','输入总NRMSE','模型指标','模型变化均值','模型状态','科学指标','科学状态','配置来源']} | dict(同组配置数=len(uu),同组方法数=len({x['方法'] for x in uu.values()})))
    table('可比条件与无攻击审查', audit)

    # Every measured condition remains, even if the baseline or decoder fails.
    eligibility = []
    for r in normalized:
        if r['功能'] != 'message':
            continue
        for tau in THRESHOLDS:
            passed = message_pass(r, tau)
            reason = ('无攻击未通过' if not r['无攻击通过'] else '存在解码异常或BER缺失'
                      if num(r['解码异常次数']) != 0 or num(r['BER有效次数']) != num(r['观测数'])
                      else 'BER超出要求' if not passed else '满足本批恢复要求')
            eligibility.append({k:r[k] for k in ['条件ID','比较组','配置输入ID','数据集','名称','配置ID','方法','参数','攻击','攻击代码','强度百分比','BER均值','BER最小','BER最大','BER有效次数','观测数','解码异常次数','CRC核验次数','CRC失败次数','输入总NRMSE','模型指标','模型变化均值','科学指标']} | dict(平均BER上限=tau,满足要求=passed,判定原因=reason))
    table('消息恢复条件筛选', eligibility)
    summaries, pairs = [], []
    eg = defaultdict(list)
    for r in eligibility:
        eg[r['比较组'], r['攻击代码'], r['强度百分比'], r['平均BER上限']].append(r)
    # Include comparison groups for which an attack is entirely unsupported.
    for gid, uu in groups.items():
        if next(iter(uu.values()))['功能'] != 'message':
            continue
        for attack, level, tau in itertools.product(ATTACKS, LEVELS, THRESHOLDS):
            eg.setdefault((gid, attack, str(level), tau), [])
    for (gid, attack, level, tau), rr in sorted(eg.items()):
        all_group = list(groups[gid].values()); present = {r['配置ID'] for r in rr}
        passed = [r for r in rr if r['满足要求']]
        dominated = set()
        for a, b in itertools.combinations(passed, 2):
            aa, bb = normalized_by_id[a['条件ID']], normalized_by_id[b['条件ID']]
            relation = compare(json.loads(aa['用途成本向量']), json.loads(bb['用途成本向量']))
            if relation == 'A各项不高且至少一项更低': dominated.add(b['配置ID'])
            if relation == 'B各项不高且至少一项更低': dominated.add(a['配置ID'])
            pairs.append(dict(比较组=gid,数据集=a['数据集'],名称=a['名称'],攻击=a['攻击'],强度百分比=level,平均BER上限=tau,
                配置A=a['配置ID'],配置B=b['配置ID'],方法A=a['方法'],方法B=b['方法'],用途比较=relation,
                成本A=aa['用途成本向量'],成本B=bb['用途成本向量'],条件A=a['条件ID'],条件B=b['条件ID']))
        absent = [r for r in all_group if r['配置ID'] not in present]
        inv_lookup = {(x['配置ID'],x['攻击代码']):x for x in inventory}
        summaries.append(dict(比较组=gid,数据集=all_group[0]['数据集'],名称=all_group[0]['名称'],攻击=ATTACKS[attack],强度百分比=level,平均BER上限=tau,
            同条件配置数=len(all_group),本条件已测配置数=len(rr),满足要求配置数=len(passed),
            满足要求配置=';'.join(r['配置ID'] for r in passed),满足要求方法=';'.join(sorted({r['方法'] for r in passed})),
            未被同组配置全面降低用途代价=';'.join(r['配置ID'] for r in passed if r['配置ID'] not in dominated),
            有更低已测用途代价的同组配置=';'.join(sorted(dominated)),
            未满足要求=';'.join(r['配置ID']+':'+r['判定原因'] for r in rr if not r['满足要求']),
            不支持或未测=';'.join(r['配置ID']+':'+inv_lookup.get((r['配置ID'],attack),{}).get('当前状态','未测') for r in absent),
            条件ID=';'.join(r['条件ID'] for r in rr)))
    table('方法选择汇总', summaries)
    table('达标配置用途对照', pairs)

    # Two transparent empirical detection scenarios. No population guarantee/AUC.
    det = []
    for r in normalized:
        if r['功能'] == 'message':continue
        positive_field = {'presence_detection':'检出率','source_verification':'来源核验接受率','fragile_integrity':'篡改检出率'}[r['任务']]
        for name,tpr,fpr in [('全部检出且未观察到误报',1.,0.),('检出率至少95%且观察误报率至多5%',.95,.05)]:
            reasons=[]
            if not r['无攻击通过']:reasons.append('无攻击正确核验失败')
            if not r['无攻击错误密钥试验数']:reasons.append('无攻击负例缺失')
            elif r['无攻击错误密钥误报次数']/r['无攻击错误密钥试验数'] > fpr:reasons.append('无攻击负例误报超限')
            if r['无水印正确密钥接受数']:reasons.append('原始无水印数据被接受')
            if num(r[positive_field]) is None or num(r[positive_field]) < tpr:reasons.append('攻击后任务成功率未达到要求')
            if num(r['错误密钥误报率']) is None or num(r['错误密钥误报率']) > fpr:reasons.append('攻击后错误密钥误报超限')
            if any(num(r[k]) != 0 for k in ['核验异常次数','错误密钥异常次数','无效攻击次数']) or r['无攻击错误密钥异常次数']:reasons.append('异常或无效操作须单独审查')
            det.append({k:r[k] for k in ['条件ID','比较组','配置输入ID','数据集','名称','配置ID','方法','任务','输入形状','攻击','攻击代码','强度百分比','无攻击接受数','无攻击凭据数','无攻击错误密钥误报次数','无攻击错误密钥试验数','无水印正确密钥接受数','正例有效次数','错误密钥误报次数','错误密钥有效次数','核验异常次数','错误密钥异常次数','无效攻击次数','输入总NRMSE','模型指标','模型变化均值','科学指标']} | dict(筛选情景=name,任务成功率=r[positive_field],错误密钥误报率=r['错误密钥误报率'],满足观察要求=not reasons,原因='；'.join(reasons) or '满足本批观察要求；非总体误报率保证'))
    table('检测与零水印条件筛选', det)

    # All old parameter points retained, including clean failures and untested attacks.
    param_points, param_effects, parameter_summary = [], [], []
    by_config = defaultdict(list)
    for r in normalized:
        if r['功能']=='message':by_config[r['配置ID']].append(r)
    for s in series:
        cids = s['配置编号'].split(';')
        measured = [cid for cid in cids if cid in by_config]
        if not measured:continue
        for cid in cids:
            m=master[cid]; rr=by_config.get(cid,[])
            param_points.append(dict(参数系列=s['参数系列'],数据集=m['dataset'],名称=s['数据集'],方法=s['方法'],参数名=s['参数名'],参数值=m['parameter_value'],配置ID=cid,
                无攻击状态=m['clean_status'],无攻击BER最大=m['clean_BER_max'],共同攻击条件数=len(rr),
                输入总NRMSE=m['total_NRMSE_input'],模型变化均值=m['ML_change_mean'],科学指标=rr[0]['科学指标'] if rr else m['science_summary'],
                其他参数核对=s['其他参数核对'],凭据核对=s['凭据核对'],未测说明='' if rr else '无共同攻击结果；保留无攻击失败或范围外参数点'))
        vv=sorted((float(master[cid]['parameter_value']),cid) for cid in measured)
        if len(vv)<2:continue
        assert s['其他参数核对']=='其他参数记录一致',s['参数系列']
        # QIM newly reused products must carry the same credentials and input indices.
        if all(cid in jobs and jobs[cid].get('products') for _,cid in vv):
            assert len({pack([p['credentials_sha256'] for p in jobs[cid]['products']]) for _,cid in vv})==1
            assert len({jobs[cid]['indices_sha256'] for _,cid in vv})==1
        for (va,ca),(vb,cb) in zip(vv,vv[1:]):
            aa={(r['攻击代码'],r['强度百分比']):r for r in by_config[ca]}
            bb={(r['攻击代码'],r['强度百分比']):r for r in by_config[cb]}
            for k in sorted(set(aa)&set(bb)):
                a,b=aa[k],bb[k]
                assert a['比较组']==b['比较组'],(ca,cb)
                delta=num(b['BER均值'])-num(a['BER均值']) if num(a['BER均值']) is not None and num(b['BER均值']) is not None else None
                label='BER降低' if delta is not None and delta < -1e-12 else 'BER升高' if delta is not None and delta > 1e-12 else 'BER不变' if delta is not None else 'BER缺失'
                param_effects.append(dict(参数系列=s['参数系列'],数据集=a['数据集'],名称=a['名称'],方法=a['方法'],参数名=s['参数名'],较小参数=va,较大参数=vb,配置A=ca,配置B=cb,
                    攻击=a['攻击'],攻击代码=k[0],强度百分比=k[1],BER_A=num(a['BER均值']),BER_B=num(b['BER均值']),BER变化=delta,保护变化=label,
                    解码异常A=a['解码异常次数'],解码异常B=b['解码异常次数'],NRMSE_A=num(a['输入总NRMSE']),NRMSE_B=num(b['输入总NRMSE']),
                    NRMSE增加=num(b['输入总NRMSE'])-num(a['输入总NRMSE']) if num(b['输入总NRMSE']) is not None and num(a['输入总NRMSE']) is not None else '',模型指标=a['模型指标'],模型变化A=a['模型变化均值'],模型变化B=b['模型变化均值'],
                    科学指标A=a['科学指标'],科学指标B=b['科学指标'],用途比较=compare(json.loads(a['用途成本向量']),json.loads(b['用途成本向量'])),
                    条件A=a['条件ID'],条件B=b['条件ID']))
        for attack in ATTACKS:
            for level in LEVELS:
                rr=[r for _,cid in vv for r in by_config[cid] if r['攻击代码']==attack and int(r['强度百分比'])==level]
                if len(rr)<2:continue
                values=[num(r['BER均值']) for r in rr]
                direction='含异常或缺失，不能判断' if any(v is None for v in values) or any(num(r['解码异常次数']) for r in rr) else ('均为零' if all(v==0 for v in values) else '不变' if max(values)-min(values)<=1e-12 else '单调不增' if all(b<=a+1e-12 for a,b in zip(values,values[1:])) else '单调不减' if all(b>=a-1e-12 for a,b in zip(values,values[1:])) else '非单调')
                parameter_summary.append(dict(参数系列=s['参数系列'],数据集=rr[0]['数据集'],名称=s['数据集'],方法=s['方法'],参数名=s['参数名'],攻击=ATTACKS[attack],攻击代码=attack,强度百分比=level,
                    已测参数=';'.join(str(v) for v,cid in vv if any(r['配置ID']==cid for r in rr)),BER序列=pack(values),BER变化方向=direction,
                    NRMSE序列=pack([num(r['输入总NRMSE']) for r in rr]),模型变化序列=pack([num(r['模型变化均值']) for r in rr]),
                    BER等于零的参数=';'.join(master[r['配置ID']]['parameter_value'] for r in rr if message_pass(r,0)),
                    配置ID=';'.join(r['配置ID'] for r in rr),条件ID=';'.join(r['条件ID'] for r in rr)))
    table('参数全部已测点与缺项',param_points)
    table('相邻参数保护与用途变化',param_effects)
    table('参数系列攻击结果',parameter_summary)

    table('AK双参数系列联合结果',rows('reports/rp1_nonqim_joint_v1/AK双参数系列联合结果.csv'))

    # Broad views carry explicit per-dataset denominators; no overall method score.
    cross=[]
    for method in sorted({r['方法'] for r in normalized if r['功能']=='message'}):
        for attack in ATTACKS:
            for level in LEVELS:
                rr=[r for r in normalized if r['功能']=='message' and r['方法']==method and r['攻击代码']==attack and int(r['强度百分比'])==level]
                if not rr:continue
                for tau in THRESHOLDS:
                    ds=sorted({r['数据集'] for r in rr}); passed=sorted({r['数据集'] for r in rr if message_pass(r,tau)})
                    cross.append(dict(方法=method,攻击=ATTACKS[attack],强度百分比=level,平均BER上限=tau,有测试数据集数=len(ds),至少一个参数满足要求的数据集数=len(passed),
                        满足数据集=';'.join(passed),未满足数据集=';'.join(d for d in ds if d not in passed),
                        解释='方法自身已测范围描述；不同方法输入规模及可执行范围不同，不作胜率排名',条件ID=';'.join(r['条件ID'] for r in rr)))
    table('跨数据集恢复范围',cross)
    detsumm=[]
    dd=defaultdict(list)
    for r in det:
        dd[r['配置输入ID'],r['筛选情景'],r['攻击代码']].append(r)
    for (uid,scenario,attack),rr in sorted(dd.items()):
        rr.sort(key=lambda r:int(r['强度百分比']))
        detsumm.append({k:rr[0][k] for k in ['配置输入ID','比较组','数据集','名称','配置ID','方法','任务','输入形状','无攻击接受数','无攻击凭据数','无攻击错误密钥误报次数','无攻击错误密钥试验数','输入总NRMSE','模型指标','模型变化均值','科学指标']} | dict(筛选情景=scenario,攻击=ATTACKS[attack],
            已测强度=';'.join(r['强度百分比'] for r in rr),满足观察要求的强度=';'.join(r['强度百分比'] for r in rr if r['满足观察要求']),
            任务成功率序列=pack([num(r['任务成功率']) for r in rr]),错误密钥误报率序列=pack([num(r['错误密钥误报率']) for r in rr]),
            未满足原因='；'.join(sorted({r['原因'] for r in rr if not r['满足观察要求']})),条件ID=';'.join(r['条件ID'] for r in rr)))
    table('检测与零水印可选范围',detsumm)
    table('已有缺失与不支持',inventory)

    verify=dict(status='passed',analysis_scope='saved observations only',conditions=len(normalized),
        observations=sum(int(r['观测数']) for r in normalized),configuration_inputs=len(audit),groups=len(groups),
        message_configs=len(by_config),message_conditions=sum(r['功能']=='message' for r in normalized),
        presence_conditions=sum(r['功能']=='presence' for r in normalized),zero_conditions=sum(r['功能']=='zero' for r in normalized),
        detection_exceptions=sum(int(r['核验异常次数'] or 0) for r in normalized),decoder_exceptions=sum(int(r['解码异常次数'] or 0) for r in normalized),
        supplemental_science_configs=sorted(extra),parameter_series_with_multiple_attacked_points=len({r['参数系列'] for r in parameter_summary}),
        presence_parameter_series=2, presence_fixed_operating_threshold=2.7500000000000004,
        thresholds=THRESHOLDS,new_experiments=False,overall_ranking=False,
        table_rows={k:len(v) for k,v in TABLES.items()})
    (OUT/'analysis_checks.json').write_text(json.dumps(verify,ensure_ascii=False,indent=2)+'\n')
    MANIFEST[str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUT/'source_manifest.json').write_text(json.dumps(MANIFEST,ensure_ascii=False,indent=2)+'\n')
    from scripts.rp1 import analyze_results_systematically_v1 as excel
    excel.OUT=OUT
    excel.make_workbook(list(TABLES.items()))
    (OUT/'三张系统分析表.xlsx').replace(OUT/'共同保护要求下的方法与参数比较.xlsx')
    print(json.dumps(verify,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
