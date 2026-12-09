"""Export existing, public measurement metadata; never execute experiments or open a writable DB."""
import hashlib
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'apps/watermark-console/public/data/selection-cases'
V5 = 'reports/system_maintenance/console_joint_v5'
V6 = 'reports/system_maintenance/console_joint_v6'


def read(path):
    return json.loads((ROOT / path).read_text())


def select(value, names):
    return {k: value[k] for k in names.split() if k in value}


def public_record(r):
    return select(r, 'id kind status phase created_at updated_at method field parameters origin_plan_id record_sha256 condition_sha256 condition protocol metrics artifacts error basic_checks_passed overall_requirements timings_seconds selection_summary')


def public_joint(j):
    out = select(j, 'task rows rmse_increase_max scope')
    out['task'] = public_record(j['task'])
    out['rows'] = []
    for r in j['rows']:
        row = select(r, 'candidate execution_id clean_ber status reason')
        row['utility'] = public_record(r['utility']) if r['utility'] else None
        row['conditions'] = []
        for c in r['conditions']:
            cell = select(c, 'attack intensity_percent ber_max ber status reason')
            cell['record'] = public_record(c['record']) if c.get('record') else None
            row['conditions'].append(cell)
        out['rows'].append(row)
    return out


def check_no_secrets(value):
    if isinstance(value, dict):
        assert not ({'message', 'key', 'private_json', 'source_indices', 'raw'} & value.keys()), 'Private field in public snapshot'
        for v in value.values():
            check_no_secrets(v)
    elif isinstance(value, list):
        for v in value:
            check_no_secrets(v)


def export(case_id, title, source, store, description, limitations, other=None, default='zero_10_50'):
    data = read(source)
    plan = select(data['plan'], 'id revision created_at record_sha256 kind dataset spec global_checks candidates method_summaries catalog')
    db = sqlite3.connect(f'file:{ROOT / store}/console.sqlite3?mode=ro', uri=True)
    records = []
    for cid, payload, assessment in db.execute('''SELECT l.candidate_id, e.payload, a.payload FROM execution_links l
        JOIN executions e ON e.id=l.execution_id LEFT JOIN execution_assessments a
        ON a.execution_id=e.id AND a.plan_id=l.plan_id WHERE l.plan_id=? ORDER BY e.id''', (plan['id'],)):
        records.append({'candidate_id': cid, 'record': public_record(json.loads(payload)), 'assessment': json.loads(assessment) if assessment else None})
    db.close()
    labels = {'zero_10':'置零 10%', 'zero_10_50':'置零 10%＋50%', 'delete_10_50':'删除 10%＋50%', 'all_four':'置零与删除，共四项条件'}
    views = []
    for model_label, block in [('原登记模型', data), *(([('Ridge 模型', read(other))]) if other else [])]:
        for scope_id, scope in block['scopes'].items():
            views.append({'id': ('ridge_' if model_label=='Ridge 模型' else '')+scope_id,
                          'label': (model_label+' · ' if other else '')+labels[scope_id],
                          'attackPlan': data['scopes'][scope_id]['protection']['attack_plan'], 'joint': public_joint(scope.get('joint',scope))})
    sources = [source] + ([other] if other else [])
    out = {'id':case_id, 'title':title, 'description':description, 'limitations':limitations, 'defaultView':default,
           'sources':[{'path':p,'sha256':hashlib.sha256((ROOT/p).read_bytes()).hexdigest()} for p in sources],
           'plan':plan, 'records':records, 'views':views, 'newExperiments':0}
    check_no_secrets(out)
    # Comparison groups must share message/key and implementation versions.
    groups = {json.dumps(select(e['record']['condition'], 'message_bits message_sha256 key_sha256 executor_sources'), sort_keys=True) for e in records}
    assert len(groups)==1, f'{case_id}: multiple comparison groups'
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{case_id}.json').write_text(json.dumps(out, ensure_ascii=False, separators=(',',':'))+'\n')
    return {'id':case_id, 'title':title, 'description':description}


def main():
    cases = [export('wine','Wine · 酒质预测',f'{V6}/wine_results.json','results/system_console_joint_v6',
        '固定历史训练／验证划分；3906 行，仅允许修改 alcohol；64 bit 消息。',
        ['原始模型 RMSE 0.675346，优于训练均值基线；沿用已有划分，不视为全新独立测试集。',
         '用途阈值为原始 RMSE 的 1%（0.00675346），在嵌入前登记。8 组已测配置均满足用途上限，不能由本例声称用途筛选改变了选择。',
         'Shehab 在已测参数下无攻击 BER 均大于 0；删除攻击对当前 QIM 接口不支持。']),
      export('energy','Energy · 用电量预测',f'{V5}/full_energy/energy_full_results.json','results/system_console_joint_v5',
        '19735 行，仅允许修改 T1；共同单值预算 1°C；64 bit 消息。',
        ['原登记 Extra Trees 未通过均值基线检查；Ridge 优于均值基线，但 R² 约 0.084，预测能力有限。',
         '原登记用途上限为 RMSE 增量 0.1 Wh。可在本地预览 0.5 Wh；放宽后的结果属于事后阈值分析，不是原实验通过。',
         'Shehab 0.1 的执行中断保留为待确认；没有补跑或填充指标。'],
        other=f'{V5}/full_energy/ridge_results.json',default='ridge_delete_10_50'),
      export('bike','Bike · 租赁量预测',f'{V5}/bike_results.json','results/system_console_joint_v5',
        '4096 行，仅允许修改 temp；64 bit 消息；固定 Extra Trees 回归模型。',
        ['temp 是原数据的归一化温度，参数以原字段尺度表示，不换算成摄氏度。',
         '模型 RMSE 约 64.047，均值基线约 179.946；只说明当前划分下的固定模型用途。',
         'Shehab 在已测参数下无攻击恢复未达要求；保留其用途测量，但不能据此推荐。'])]
    (OUT/'index.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'cases':cases,'output':str(OUT),'new_experiments':0},ensure_ascii=False))

if __name__ == '__main__':
    main()
