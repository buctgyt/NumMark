#!/usr/bin/env python3
"""Normalize verified, existing evidence and replay use-constraint case studies.

Does not embed, predict, train or attack. Source manifests are checked before use.
"""
from pathlib import Path
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from watermark.system.web.selection import evaluate, metric, sha, PROTOCOL

OUT = ROOT / 'reports/rp1_use_selection_v1'
SEL = 'reports/rp1_current_selection_v1/'
COND = 'reports/rp1_e2_conditions_v1/'
SCIENCE = {
 'E2-03': ('MHW 成员改变', '%'), 'E2-27': ('速度差异 RMSE', '原速度单位'),
 'E2-41': ('能量残差变化', 'Wh'), 'E2-44': ('日均 PM2.5 变化 RMS', 'μg/m³'),
 'E2-42': ('水胶比变化', '无量纲'), 'E2-39': ('加速度模长 RMSE', 'g'),
 'E2-29': ('时间差分 RMSE', 'K'), 'E2-31': ('32 日径流变化', 'mm'),
 'E2-35': ('II 导联峰序列改变', '%'), 'E2-38': ('Top20 基因集合损失', '%'),
 'E2-43': ('标准化响应 RMSE', '标准化单位'), 'E2-22': ('坡度 RMSE', '度')}
PRIMARY = {'macro_f1_drop_pp': ('全体评分记录 · Macro-F1 下降', '百分点'),
 'rmse_relative_increase_percent': ('全体评分记录 · RMSE 相对增加', '%'),
 'mhw_membership_change_percent': ('全体评分记录 · MHW 成员改变', '%'),
 'slope_change_rmse_degrees': ('全体评分记录 · 坡度改变 RMSE', '度')}
ATTACKS = {'delete':'删除', 'update':'更新', 'replace':'替换', 'zero':'置零', 'multifaceted':'复合扰动'}


def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def build():
    approved, sources = {}, {}
    for directory in [SEL, COND]:
        p = ROOT / directory / 'verification.json'
        data = json.loads(p.read_text())
        sources[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
        approved.update(data['sources'])
        approved.update({(k if '/' in k else directory + k): v for k,v in data['outputs'].items()})
    def read(path, kind='csv'):
        p = (ROOT / path).resolve()
        p.relative_to(ROOT)
        raw = p.read_bytes(); digest = hashlib.sha256(raw).hexdigest()
        if path not in approved or digest != approved[path]:
            raise ValueError('Evidence hash mismatch or unregistered source: ' + path)
        sources[path] = digest
        if kind == 'json': return json.loads(raw)
        return list(csv.DictReader(raw.decode('utf-8-sig').splitlines()))
    base = read(SEL + 'current_configuration_selection.csv')
    params = read(SEL + 'full_parameters.json', 'json')
    science = {(r['dataset'], r['method']): r for r in read(COND + 'science_field_dependencies.csv')}
    repeats, decomposition, fields = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in read(COND + 'prediction_scope_repeats.csv'): repeats[r['dataset'],r['method']].append(r)
    for r in read(COND + 'modification_decomposition_repeats.csv'): decomposition[r['dataset'],r['method']].append(r)
    for r in read(COND + 'field_changes.csv'): fields[r['dataset'],r['method']].append(r)
    costs = {(r['dataset'], r['method']): r for r in read(SEL + 'native_cost_rankings.csv')}
    attacks = read(SEL + 'attack_rankings.csv')
    candidates = []
    for r in base:
        key = r['dataset'], r['method']; cid = r['configuration_id']
        record = read(r['source'], 'json')
        rr = repeats[key]; ff = fields[key]
        mm = {}
        def add(name, label, unit, values=(), expected=3, scope='full', **extra):
            mm[name] = metric(label, unit, values, expected, scope, **extra)
        def summarized(name, label, unit, avg, low, high, expected=3, n=3, scope='full', **extra):
            mm[name] = dict(label=label,unit=unit,mean=num(avg),min=num(low),max=num(high),
                            n=n,expected=expected,scope=scope,statistic='mean',**extra)
        label, unit = PRIMARY[r['primary_metric']]
        summarized('task_loss', '水印增量 · '+label, unit, r['task_change'],r['task_min'],r['task_max'],
                   n=len(record['checks']), source=r['source'])
        add('total_task_loss','完整流程 · '+label,unit,[num(x.get('task',{}).get('total',{}).get('primary')) for x in record['checks']], source=r['source'])
        # All 529 configurations belong to the verified clean-recovery universe.
        add('clean_ber','无扰动 · 水印 BER','0–1',[num(r['BER'])]*len(record['checks']),scope='input',source=SEL+'current_configuration_selection.csv')
        add('nrmse','水印增量 · 全体数据 NRMSE','无量纲',
            [num(x['nrmse_full']) for x in decomposition[key]], source=COND+'modification_decomposition_repeats.csv')
        for scope, label in [('full','全体评分记录'),('input','输入及其依赖记录'),('modified','被修改的评分记录')]:
            if r['primary_metric'] == 'macro_f1_drop_pp':
                add(scope+'_label_change',label+' · 预测标签改变','%', [num(x.get(scope+'_label_change_percent')) for x in rr],scope=scope,
                    source=COND+'prediction_scope_repeats.csv')
            if r['primary_metric'] == 'rmse_relative_increase_percent':
                add(scope+'_rmse_increase',label+' · RMSE 相对增加','%', [num(x.get(scope+'_task_rmse_increase_percent')) for x in rr],scope=scope,
                    source=COND+'prediction_scope_repeats.csv')
        add('side_bytes','辅助信息大小','byte',[num(x.get('side_bytes')) for x in record['checks']],scope='input',source=r['source'])
        for phase, title in [('embed','嵌入'),('extract','提取')]:
            add(phase+'_ms', title+'耗时（默认中位数）','ms',scope='input')
            c = costs.get(key)
            if c and c['input_sha256']==r['input_sha256'] and int(float(c['message_bits']))==int(float(r['message_bits'])) and c['status']=='complete':
                summarized(phase+'_ms',title+'耗时（默认中位数）','ms',
                    num(c[phase+'_seconds_median'])*1000, num(c[phase+'_seconds_min'])*1000,
                    num(c[phase+'_seconds_max'])*1000,expected=3,n=int(c['measured_repeats']),scope='input',source=SEL+'native_cost_rankings.csv')
            mm[phase+'_ms']['statistic']='median'
        for attack, title in ATTACKS.items():
            add('attack:'+attack+':50:ber',title+' 50% · 水印 BER','0–1',expected=90,scope='attacked_input')
        if r['dataset']=='D24' and r['attack_available']=='True':
            for a in attacks:
                if a['method']!=r['method'] or a['configuration']!='selected' or a['input_sha256']!=r['input_sha256'] or int(a['message_bits'])!=int(float(r['message_bits'])) or int(a['input_rows'])!=int(float(r['input_rows'])): continue
                name='attack:'+a['attack']+':'+a['level']+':ber'
                summarized(name,ATTACKS[a['attack']]+' '+a['level']+'% · 水印 BER','0–1',a['BER_mean'],a['BER_min'],a['BER_max'],
                    expected=int(a['observations']), n=int(a['BER_defined_observations']) if a['complete']=='True' else 0,scope='attacked_input',source=SEL+'attack_rankings.csv',
                    decoder_failure_fraction=num(a['decoder_failure_fraction']),erasure_fraction=num(a['erasure_fraction_mean']))
        dependency = None
        if key in science:
            s=science[key]; title,unit=SCIENCE[s['definition_id']]
            summarized('science_loss',title,unit,s['science_change'],s['science_min'],s['science_max'],source=COND+'science_field_dependencies.csv', definition_id=s['definition_id'])
            dependency=dict(definition_id=s['definition_id'], required_fields=s['required_fields'].split(';'),
                relevant_fields_modified=s['relevant_fields_modified']=='True',
                unchanged_by_untouched_inputs=s['unchanged_by_untouched_inputs']=='True')
        scope_counts = {k: [num(x.get(v)) for x in rr] for k,v in
            [('full','scoring_records'),('input','input_scoring_records'),('modified','modified_records')]}
        known=sorted({x['field'] for x in ff})
        watermark_modified=sorted({x['field'] for x in ff if (num(x['modified_fraction']) or 0)>0})
        total_stats=[[x for x in check['validation_statistics'] if x['comparison']=='total'] for check in record['checks']]
        modified=sorted({x['field'] for stats in total_stats for x in stats if (num(x['modified_fraction']) or 0)>0})
        fields_complete=len(total_stats)==3 and all(all(any(x['field']==f and num(x['modified_fraction']) is not None for x in stats) for f in known) for stats in total_stats)
        candidates.append(dict(id=cid,dataset=r['dataset'],dataset_name=r['dataset_name'],method=r['method'],
            group=r['restricted_group_id'],base_group=r['group_id'],input_sha256=r['input_sha256'],
            input_rows=int(float(r['input_rows'])),message_bits=int(float(r['message_bits'])),
            original_required={'True':True,'False':False}.get(r['original_required']),
            parameter_summary=r['parameter_summary'],parameters=params[cid],
            known_fields=known,modified_fields=modified,watermark_modified_fields=watermark_modified,
            fields_complete=bool(ff) and fields_complete,field_protection_reference='original_before_representation',
            scope_counts=scope_counts,dependency=dependency,metrics=mm,
            evidence=dict(record=r['source'],record_sha256=sources[r['source']],
                          products=[dict(path=x['saved_product'],sha256=x['artifact_sha256']) for x in record['checks']])) )
    assert len(candidates)==529 and len({c['id'] for c in candidates})==529
    return dict(protocol=PROTOCOL,source={'kind':'benchmark','name':'RP1 已保存研究配置 · 2026-11-03','snapshot':'rp1-use-v1'},
                candidates=candidates,source_files=sources,notes=[
        '研究配置包含 29 种消息/指纹方法的实现与适配，不等于网页已支持在线运行这些方法；在线嵌入仍为 QIM、LSB。',
        '本证据集只含 529 个已验证可恢复配置；不兼容组合、检测型与零水印方案未纳入。',
        '研究扰动 BER 主要来自森林数据；这里的任务指标来自无扰动产物，两者并列筛选不表示已有扰动后任务效用证据。',
        '成本只在相同输入与配置有测量时使用：默认取三次测量中位数，不包含构造、训练和磁盘 I/O；不是网页端到端时间。',
        '研究水印增量以表示转换后的参考为基线；完整流程任务损失以转换前原始数据为基线。字段保护检查完整流程改动，包含表示转换；用途字段依赖仍按原用途对照定义解释。',
        '三次保存产物是重复条件，不是三个独立数据集；记录数与输入覆盖不应互换。'])


def cases(evidence):
    specs = [
      ('forest','D24','',[
        ('01 全局用途', [('clean_ber',0),('task_loss',.01),('full_label_change',1)]),
        ('02 局部用途', [('clean_ber',0),('task_loss',.01),('modified_label_change',1)]),
        ('03 同时满足全局与局部', [('clean_ber',0),('task_loss',.01),('full_label_change',1),('modified_label_change',1)]),
        ('04 加入更新扰动与嵌入成本', [('clean_ber',0),('task_loss',.01),('full_label_change',1),('modified_label_change',1),('attack:update:50:ber',.1),('embed_ms',100)]),
        ('05 再要求高程字段保持不变', [('clean_ber',0),('task_loss',.01),('full_label_change',1),('modified_label_change',1),('attack:update:50:ber',.1),('embed_ms',100)])]),
      ('rna','D21','cf9923724410d74c',[
        ('01 分类用途', [('clean_ber',0),('task_loss',0)]),
        ('02 同时保持 Top20 基因集合', [('clean_ber',0),('task_loss',0),('science_loss',0)])]),
      ('bike','D03','a841210155bc6b3f',[
        ('01 全体预测用途', [('clean_ber',0),('task_loss',1)]),
        ('02 加入局部预测用途', [('clean_ber',0),('task_loss',1),('modified_rmse_increase',1)]),
        ('03 要求更新扰动证据', [('clean_ber',0),('task_loss',1),('modified_rmse_increase',1),('attack:update:50:ber',.1)])])]
    results=[]; changes=[]; presets=[]
    for case,ds,group,steps in specs:
        previous={}
        for i,(name,constraints) in enumerate(steps):
            request=dict(dataset=ds,group=group,constraints=[dict(metric=k,limit=v) for k,v in constraints])
            if case=='forest' and i==4: request['protected_fields']=['Elevation']
            decision=evaluate(evidence,request)
            current={r['candidate']['id']: r['status'] for r in decision['results']}
            transitions=[dict(configuration_id=k,before=previous.get(k,'unfiltered'),after=v,
                              reasons=[c for r in decision['results'] if r['candidate']['id']==k for c in r['checks'] if c['status']!='pass'])
                         for k,v in current.items() if previous.get(k)!=v]
            results.append(dict(case=case,step=name,request=decision['request'],counts=decision['counts'],transitions=transitions))
            for row in decision['results']:
                changes.append(dict(case=case,step=name,configuration_id=row['candidate']['id'],group=row['candidate']['group'],
                                    previous=previous.get(row['candidate']['id'],'unfiltered'),status=row['status'],
                                    reasons='; '.join(x['label']+': '+x['reason'] for x in row['checks'] if x['status']!='pass')))
            previous=current
            if i=={'forest':2,'rna':1,'bike':1}[case]:
                presets.append(dict(id=case,label={'forest':'森林 · 全局＋局部','rna':'RNA-Seq · 分类＋基因集合','bike':'Bike · 全局＋局部回归'}[case],request=decision['request']))
    # Predeclared grid documents sensitivity; it is retrospective, not external validation.
    sensitivity=[]
    for case,ds,group,metric_id,grid in [
        ('forest','D24','','modified_label_change',[0,.1,.5,1,2,5]),
        ('rna','D21','cf9923724410d74c','science_loss',[0,.1,.5,1,2,5]),
        ('bike','D03','a841210155bc6b3f','task_loss',[0,.001,.01,.1,1,10,300])]:
        for threshold,mode in [(v,m) for v in grid for m in ['mean','observed_max']]:
            d=evaluate(evidence,dict(dataset=ds,group=group,summary_mode=mode,constraints=[dict(metric=metric_id,limit=threshold)]))
            sensitivity.append(dict(case=case,metric=metric_id,limit=threshold,summary_mode=mode,group_count=d['group_count'],candidate_count=d['candidate_count'],**d['counts'],
                                    retained_ids=';'.join(r['candidate']['id'] for r in d['results'] if r['status']=='retained')))
    return dict(protocol=PROTOCOL,interpretation='事后用途阈值示例；不构成领域容忍度标准或独立推荐验证。',cases=results,presets=presets),changes,sensitivity


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    evidence=build()
    (OUT/'evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
    study,changes,sensitivity=cases(evidence)
    (OUT/'cases.json').write_text(json.dumps(study,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    for name,rows in [('candidate_changes.csv',changes),('threshold_sensitivity.csv',sensitivity)]:
        with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    verified=dict(status='verified',protocol=PROTOCOL,evidence_sha256=sha(evidence),
        configurations=len(evidence['candidates']),datasets=len({c['dataset'] for c in evidence['candidates']}),
        source_files_verified=len(evidence['source_files']),source_verification='consumed tables and record.json hashes checked against prior manifests; saved product hashes carried forward, products not re-read',
        new_embeddings=0,new_predictions=0,new_training=0,new_attacks=0,
        analysis_code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__).resolve(),ROOT/'src/watermark/system/web/selection.py']},
        outputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir() if p.name in ['evidence.json','cases.json','candidate_changes.csv','threshold_sensitivity.csv']})
    (OUT/'verification.json').write_text(json.dumps(verified,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(verified,ensure_ascii=False))
    for c in study['cases']: print(c['case'],c['step'],c['counts'])

if __name__=='__main__': main()
