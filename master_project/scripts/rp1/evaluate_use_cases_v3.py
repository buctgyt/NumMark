#!/usr/bin/env python3
"""Retrospective, source-bound use-case comparison. No embedding/model inference."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import platform
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT/'configs/rp1/use_case_evaluation_v3/requirements.json'
CORE = ROOT/'results/rp1_core_evaluation_v1'
TARGET = ROOT/'results/rp1_targeted_validation_v2'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''): h.update(block)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def write_csv(path, values):
    keys = list(dict.fromkeys(k for r in values for k in r))
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(values)


def number(value):
    if value is None or value == '': return None
    x = float(value)
    return x if math.isfinite(x) else None


def judge(record, requirement, gate=True):
    """Known failures take precedence; missing measurements never become zeros."""
    failures, missing = [], []
    for field in requirement['fields']:
        value = number(record.get(field))
        if value is None: missing.append(field); continue
        ok = value == 0 if requirement['operator'] == 'all_zero' else value <= 0
        if not ok: failures.append(f'{field}={value:g}')
    if gate is False: failures.append('input_or_observed_detection_check_failed')
    elif gate is None: missing.append('input_or_observed_detection_check')
    status = 'not_met' if failures else ('insufficient' if missing else 'met')
    return status, '; '.join(failures), '; '.join(missing)


def upper95(failures, n):
    if n < 1 or failures < 0 or failures > n: raise ValueError('Invalid binomial counts')
    return 1.0 if failures == n else float(beta.ppf(.95, failures+1, n-failures))


def zero_failure_n(target_upper, confidence=.95):
    if not 0 < target_upper < 1 or not 0 < confidence < 1: raise ValueError('Invalid design')
    return math.ceil(math.log(1-confidence)/math.log(1-target_upper))


class Analysis:
    def __init__(self, output):
        self.out = output.resolve(); self.sources = {}
        if not self.out.is_relative_to(ROOT/'results'): raise ValueError('Output must be inside results')
        if self.out.exists(): raise FileExistsError('Use a new output directory')
        self.cfg = self.read(REGISTRY)
        self.track(Path(__file__).resolve())
        self.track(ROOT/'tests/test_use_case_evaluation_v3.py')
        self.methods = {r['method_id']: r for r in self.read(ROOT/'configs/rp1/core_evaluation_v1/methods.json')['methods']}
        self.track(ROOT/'configs/rp1/core_evaluation_v1/tasks.json')
        self.daily_meta = {r['point']: r for r in self.csv(CORE/'detection/daily_imported.csv')}
        self.weekly_meta = {r['point']: r for r in self.csv(CORE/'detection/weekly_imported.csv')}
        self.weekly_info = {r['point']: r for r in self.csv(ROOT/'results/rp1_comparable_best_v8/weekly_all_configurations.csv')}
        self.repeats = {r['point']: r for r in self.csv(TARGET/'repetitions/summary.csv')}

    def track(self, path):
        path = Path(path).resolve(); key = str(path.relative_to(ROOT)); digest = sha(path)
        if key in self.sources and self.sources[key] != digest: raise ValueError('Input changed during analysis')
        self.sources[key] = digest
        return path

    def read(self, path): return json.loads(self.track(path).read_text())

    def csv(self, path):
        with self.track(path).open() as f: return list(csv.DictReader(f))

    def identity(self, point, branch, new=False):
        meta = (self.daily_meta if branch == 'daily' else self.weekly_meta)[point]
        info = meta if branch == 'daily' else self.weekly_info[point]
        method = self.methods[meta['method']]
        bits = 0 if method['detection_function'] == 'presence' else int(info['distinct_message_bits'])
        declared = 0 if bits == 0 else int(info['payload_bits'])
        evidence = self.repeats[point] if new else meta
        return dict(method=meta['method'], detection_function=method['detection_function'],
                    information_bits=bits, declared_payload_bits=declared,
                    coded_bits=240 if meta['method']=='QIM' else declared,
                    original_required=method['original_required'], secret_key=method['secret_key'],
                    side_information=method['side_information'], implementation_boundaries=method['implementation_boundaries'],
                    cohort=info['cohort'], parameters=meta['parameters'],
                    false_accept_upper95=number(evidence.get('fixed_null_upper95') if new else evidence.get('false_upper95')),
                    null_scope='fixed new r000, Original and marked, 60 families' if new else (meta.get('null_host_scope') or 'historical annual-host families; see imported detection record'),
                    detection_origin='new embedding and detector calls' if new else 'historical imported, source-bound',
                    general_scientific_usability='insufficient_actual_use_requirements',
                    reliability_scope='observed checks only; no operational FPR target registered')

    def daily(self):
        data=[]
        for r in self.csv(CORE/'science/daily.csv'):
            data.append(dict(r, batch='v1', repeat='single_historical_embedding',
                             context='all 2013-2021 years watermarked', evidence_unit='one fixed embedding; not independent across periods',
                             **self.identity(r['point'],'daily')))
        for r in self.csv(TARGET/'repetitions/metrics.csv'):
            x=dict(r, batch='v2', period='temporal_check', start='2021-01-01', end='2021-12-24',
                   context='2021 watermarked; 2013-2020 Original context', evidence_unit='new key/message pair on fixed host')
            for k in ['new','disappeared','original_split','candidate_merged','one_to_one_boundary_changed','one_to_one_category_changed']:
                x[k]=r['event_'+k]
            x['excluded_original']=r['MHW_excluded_original'];x['excluded_candidate']=r['MHW_excluded_candidate']
            x.update(self.identity(r['point'],'daily',True)); data.append(x)
        verdicts=[]
        profiles=[p for p in self.cfg['research_requirements'] if p['branch']=='daily']
        for r in data:
            gate=self.daily_meta[r['point']]['eligible']=='True' if r['batch']=='v1' else all(r[k]=='True' for k in ['input_constraints_met','correct_key_separation'])
            r['observed_input_detection_gate']=gate
            r['MHW_changed_fraction']=int(r['MHW_changes'])/int(r['MHW_denominator'])
            r['DHW_changed_fraction']=int(r['DHW_changes'])/int(r['DHW_denominator'])
            for p in profiles:
                status,failed,missing=judge(r,p,gate)
                r[p['id']]=status
                verdicts.append(dict(batch=r['batch'],point=r['point'],method=r['method'],period=r['period'],repeat=r['repeat'],
                                     purpose=p['id'],verdict=status,failure=failed,missing=missing,
                                     scope_limit=p['scope_limit'],requirement_origin='research scenario, not actual-use standard',
                                     input_detection_gate=gate,general_scientific_usability='insufficient_actual_use_requirements'))
        assert len(data)==148 and len(verdicts)==148*len(profiles)
        write_csv(self.out/'daily_comparison.csv',data);write_csv(self.out/'daily_verdicts.csv',verdicts)
        groups=defaultdict(list)
        for r in data: groups[r['batch'],r['period'],r['point']].append(r)
        summary=[]
        for (batch,period,point), rr in sorted(groups.items()):
            for p in profiles:
                counts=Counter(r[p['id']] for r in rr)
                n=len(rr); failed=counts['not_met']; known=failed+counts['met']
                summary.append(dict(batch=batch,period=period,point=point,method=rr[0]['method'],purpose=p['id'],
                                    met=counts['met'],not_met=failed,insufficient=counts['insufficient'],n=n,
                                    conditional_failure_upper95=upper95(failed,n) if batch=='v2' and known==n else '',
                                    interval_scope='pointwise, fixed host, same generation law' if batch=='v2' else 'no repeated-embedding interval',
                                    information_bits=rr[0]['information_bits'],cohort=rr[0]['cohort'],original_required=rr[0]['original_required']))
        write_csv(self.out/'daily_summary.csv',summary)
        return data,summary

    def weekly(self):
        allrows=[];summary=[]
        local={r['point']:r for r in self.csv(CORE/'downstream/lstm_seed0_local_cases.csv')}
        observed={r['point']:r for r in self.csv(CORE/'downstream/observed_inputs.csv')}
        profiles=[p for p in self.cfg['research_requirements'] if p['branch']=='weekly']
        for filename,model in [('lstm.csv','LSTM'),('pod.csv','POD')]:
            for r in self.csv(CORE/'downstream'/filename):
                x=dict(r,model=model,condition=r.get('seed',r.get('mask')),**self.identity(r['point'],'weekly'))
                for p in profiles:
                    status,fail,missing=judge(r,p,self.weekly_meta[r['point']]['eligible']=='True')
                    x[p['id']]=status;x[p['id']+'_failure']=fail;x[p['id']+'_missing']=missing
                x['evidence_unit']='fixed model seed' if model=='LSTM' else 'fixed observation mask'
                allrows.append(x)
        for point in sorted({r['point'] for r in allrows}):
            x=dict(point=point,**self.identity(point,'weekly'))
            for model in ['LSTM','POD']:
                rr=[r for r in allrows if r['point']==point and r['model']==model]
                x[model+'_conditions']=len(rr)
                for field in ['output_RMS_C','task_RMSE_change_C','original_RMSE_C']:
                    vals=[float(r[field]) for r in rr]
                    x[model+'_'+field+'_min']=min(vals);x[model+'_'+field+'_max']=max(vals)
                for p in profiles:x[model+'_'+p['id']+'_met']=sum(r[p['id']]=='met' for r in rr)
            x['LSTM_seed0_local_max_C']=local[point]['output_abs_change_C']
            x['LSTM_observed_modified_values']=observed[point]['observed_modified_values']
            x['embedding_repeats']=1;x['confidence_interval']='not estimated from model seeds or masks'
            summary.append(x)
        assert len(allrows)==304 and len(summary)==16
        write_csv(self.out/'weekly_conditions.csv',allrows);write_csv(self.out/'weekly_comparison.csv',summary)
        return summary

    def coverage(self):
        config_rows=[]
        for branch,table in [('daily',self.daily_meta),('weekly',self.weekly_meta)]:
            for pid,r in table.items():
                reasons=[]
                for k in ['limit1','limit2']:
                    if r[k] not in ['True','满足']:reasons.append(f'{k}={r[k]}')
                if r.get('reason'):reasons.append(r['reason'])
                if r['eligible']!='True' and not reasons:reasons.append('input/detection eligibility not established; see source row')
                config_rows.append(dict(branch=branch,point=pid,method=r['method'],eligible_for_core_science=r['eligible'],
                                        limit1=r['limit1'],limit2=r['limit2'],source_reason='; '.join(reasons),
                                        scientific_result='available' if r['eligible']=='True' else 'not promoted to core-science comparison',
                                        source=f'results/rp1_core_evaluation_v1/detection/{branch}_imported.csv'))
        write_csv(self.out/'configuration_coverage.csv',config_rows)
        table=self.csv(CORE/'method_coverage.csv')
        for r in table:
            m=self.methods[r['method']]
            r.update(baseline_reproduction='complete paper reproduction not required; explicit local identity retained',
                     implementation_boundaries=m['implementation_boundaries'],side_information=m['side_information'],
                     v2_new_embedding_repeats=30 if r['method'] in ['AK','HGW-OISST-adapted','QIM'] else 0)
        write_csv(self.out/'method_coverage.csv',table)
        return table

    def plan(self, data, summaries, weekly):
        # Choose new-repeat candidates by transparent existing evidence, within access/function groups.
        both=[]
        for pid in sorted({r['point'] for r in data if r['batch']=='v1'}):
            rr=[r for r in data if r['batch']=='v1' and r['point']==pid]
            if all(r['DHW_GE4']=='met' and r['DHW_GE8']=='met' for r in rr):both.append(pid)
        existence=[p for p in both if self.methods[self.daily_meta[p]['method']]['detection_function']=='presence']
        years=Counter(); paths=[]
        for p in (ROOT/'data/raw/oisst_v2_1_daily').rglob('*.nc'):
            match=re.search(r'(\d{8})',p.name)
            if match: years[match.group(1)[:4]]+=1
        self.track(ROOT/'docs/OISST_v2.1_Daily_Import_Check_v1.0.md')
        extraction=self.read(ROOT/'results/rp1_daily_mhw_dhw_v1/extraction.json')
        designs=[dict(**r,n_if_zero_failures=zero_failure_n(r['target_upper'],r['confidence']),
                      formula='ceil(log(1-confidence)/log(1-target_upper))') for r in self.cfg['validation_planning']['zero_failure_designs']]
        plan=dict(status='PLANNED_NOT_EXECUTED',source='current use-case tables; retrospective selection',
                  precision_designs=designs,precision_is_not_scientific_tolerance=True,
                  host_audit=dict(existing_extracted_start=extraction['start'],existing_extracted_end=extraction['end'],
                                  raw_file_counts=dict(sorted(years.items())),first_candidate=2022,
                                  rationale='first complete annual host after current 2021 evaluation; selected by date, not outcomes',
                                  prior_contact='raw 2022-2026 data have undergone import/quality review; 2023-07-28 was inspected as an extreme; not completely unseen raw data',
                                  independence='new watermarked evaluation period candidate; require full experiment-use audit before calling independent confirmation',
                                  windows='retain 2021 Original context and enough 2023 Original follow-up; complete-event censoring remains explicit',
                                  expanded_claim='2022-2025 chronological annual panel only if multi-year stability is the target; no all-years guarantee'),
                  items=[
                    dict(priority='P1',id='presence_stability',candidates=existence,
                         rule='all existing presence configurations preserving BOTH DHW>=4 and >=8 in BOTH historical periods; access groups remain separate',
                         purpose=['DHW_GE4','DHW_GE8','MHW_STRUCTURE','MHW_MEMBERS'],
                         design='2022 fixed annual host; 59 fresh key/message groups per configuration for candidate 5% failure-upper target if zero failures; all failures retained; 299 only if a 1% target is explicitly adopted',
                         detector='59 new wrong-key families for candidate 5% conditional false-accept bound; 299 for 1%; exact intervals if failures; separate embedding and null units',
                         stop='fixed planned n, never stop early on apparent success; compare within Original access group'),
                    dict(priority='P2',id='message_boundary',candidates=['hgw_128','nqim_0.006'],
                         purpose=['MHW_STRUCTURE','MHW_TIMING','DHW_GE4','DHW_GE8'],
                         design='new-host mechanism check with 30 paired fresh 64-bit messages and keys, matching v2 descriptive precision; not a low-failure certification',
                         reason='current 30 repetitions fail several named scientific requirements; identify boundary and failure type rather than repeat a zero-failure acceptance claim',
                         stop='retain full failure distribution; parameter tuning, if needed, is exploratory and separated from confirmation'),
                    dict(priority='P3',id='weekly_stability',candidates=['p016','p031','gahsw_b64'],
                         purpose=['RECON_OUTPUT','RECON_NO_INCREASE','RECON_ACTUAL'],
                         design='first add 30 fresh weekly embeddings per configuration on the fixed 364-week host and frozen model/masks; CUDA for neural inference; pair messages for 64-bit HGW/GAHSW',
                         reason='current 10 seeds and nine masks cover model/observation conditions, not embedding randomness; actual degradation margin still unconfirmed',
                         stop='do not retrain as a substitute for input-effect validation; size any subsequent tolerance test after target and variance are specified'),
                    dict(priority='parallel',id='actual_use_requirements',status='unconfirmed_no_external_contact',
                         action='record requirements and sources for MHW/DHW/reconstruction, including detection function/access and acceptable scientific differences; no expert preference promoted to universal threshold')],
                  pooling='new confirmation excludes selected historical trials; host-specific intervals; joint claims need predeclared joint family; multiple pointwise intervals are not simultaneous guarantees')
        dump(self.out/'validation_plan.json',plan)
        return plan

    def report(self,data,summaries,weekly,coverage,plan):
        profiles=[p for p in self.cfg['research_requirements'] if p['branch']=='daily']
        lines=['# RP1用途登记、现有结果对比与补充验证安排', '',
               '本报告落实三个步骤：登记科学结果要求，按同一成品／配置比较现有证据，再安排验证。baseline允许明确披露的重实现／适配；这不改变科学结果保持要求。此次只重组和计算既有统计，不新增嵌入或模型推理。', '',
               'Material Passport：academic-research-suite；retrospective use-case analysis；范围与数值核验见verification.json；不是新宿主确认。', '',
               '## 1. 三类用途与要求来源', '',
               '| 用途 | 领域定义与本地范围 | 严格科学结果要求 | 实际用途要求 |','|---|---|---|---|',
               '| MHW | [Hobday团队定义](https://www.marineheatwaves.org/mhw-overview.html)；四框932格点，固定季节参考 | 成员、事件结构、结构及起止、结构及类别分别判定 | 需要哪些属性、允许偏差和用途来源尚待确认 |',
               '| DHW | [NOAA方法](https://coralreefwatch.noaa.gov/product/5km/methodology.php)的OISST适配；两热带框422格点 | 日／七日等级、≥4集合、≥8集合分别判定 | 关键风险等级、漏判／误判容许量与时效尚待确认 |',
               '| 固定重建 | 固定LSTM与POD、未修改共同目标；权重与观测条件分别保存 | 输出一致、观测RMSE未增加分别判定 | 容许退化、局部要求和观测范围尚待确认 |','',
               '严格要求属于明确的研究使用情景，不能自动成为全领域最低标准；“RMSE未增加”仅为已保存数值的符号判断，不是科学等效证明。完整事件比较排除宿主边界截断的关联分量；与评分期相交的完整事件可跨评分期起止，因此事件边界统计不必与评分期成员变化次数相同。', '',
               '机器登记见[requirements.json](requirements.json)。其中baseline实现完整程度、科学领域定义、严格结果要求和实际用途状态分字段保存。', '',
               '## 2. 比较条件与覆盖', '',
               '| 本地方法 | 检测功能 | Original | 日合格／已测 | 周合格／已测 | 新嵌入次数 |','|---|---|---|---:|---:|---:|']
        for r in coverage: lines.append(f"| {r['method']} | {r['function']} | {r['original_required']} | {r['daily_eligible']}/{r['daily_configs']} | {r['weekly_eligible']}/{r['weekly_configs']} | {r['v2_new_embedding_repeats']} |")
        lines += ['', '合格指原保存／扰动约束与相应已有检测证据合格，不是科学用途通过。全部84日配置、79周配置及未进入科学比较的原因见[configuration_coverage.csv](configuration_coverage.csv)；13方法的适配边界见[method_coverage.csv](method_coverage.csv)。不将未测科学结果当作零变化。', '',
                  '29个日配置的两时段共有58条既有记录；另有三个代表各30份新成品。16个周配置含160条LSTM种子结果和144条POD掩膜结果。v1修改2013—2021全部年度，v2只修改2021且早期上下文为Original；分表解释，不合并当同一重复。', '',
                  '## 3. 日用途：满足哪些具体要求', '',
                  '表内“满足”同时要求该记录的输入／观测检测检查通过；不保证未指定的总体误报率或真实业务可用性。存在性、消息恢复、Original依赖和公开辅助信息分别保留，不统一排名。', '',
                  '| 研究要求 | v1选择期满足配置 | v1后续期满足配置 |','|---|---|---|']
        for p in profiles:
            cells=[]
            for period in ['selection','temporal_check']:
                ids=[r['point'] for r in data if r['batch']=='v1' and r['period']==period and r[p['id']]=='met']
                cells.append(', '.join(ids) or '无')
            lines.append(f"| {p['label']} | {cells[0]} | {cells[1]} |")
        lines += ['', '选择期2014—2020，后续期2021-01-01至12-24；两者仍为同一历史嵌入，后续期已使用，均不冒称独立确认。逐配置信息量、辅助信息、连续差和失败字段见[daily_comparison.csv](daily_comparison.csv)与[daily_verdicts.csv](daily_verdicts.csv)。', '',
                  '| v2代表 | 功能／信息bit／编码bit | 成员保持 | 事件结构保持 | 结构及起止保持 | 结构及类别保持 | 日及七日等级保持 | DHW≥4保持 | DHW≥8保持 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
        ids=['ak_gamma10001','hgw_128','nqim_0.006']
        for pid in ids:
            rr=[r for r in data if r['batch']=='v2' and r['point']==pid];i=rr[0]
            counts=[f"{sum(r[p['id']]=='met' for r in rr)}/30" for p in profiles]
            lines.append(f"| {pid} | {i['detection_function']} / {i['information_bits']} / {i['coded_bits']} | "+' | '.join(counts)+' |')
        lines += ['', '这张表将不同科学结果要求分开；保持某一个风险集合不意味着全部热应激等级保持，事件结构保持也不等于强度完全不变。以新密钥／消息组为单位的逐项失败率单侧95%上界见[daily_summary.csv](daily_summary.csv)；区间是固定宿主条件下的逐项区间，不是多项同时保证。30次全通过时上界仍约9.50%。三个代表的检测均30/30；固定新宿主60族联合误接受0次，上界约4.87%，不能与历史300族合并。', '',
                  '## 4. 固定重建用途', '',
                  '| 配置 | 信息bit | LSTM输出RMS范围°C | LSTM任务RMSE差范围°C | LSTM未增加条件数 | POD未增加条件数 |','|---|---:|---:|---:|---:|---:|']
        for r in weekly:
            lines.append(f"| {r['point']} | {r['information_bits']} | {r['LSTM_output_RMS_C_min']:.4g}—{r['LSTM_output_RMS_C_max']:.4g} | {r['LSTM_task_RMSE_change_C_min']:.4g}—{r['LSTM_task_RMSE_change_C_max']:.4g} | {r['LSTM_RECON_NO_INCREASE_met']}/{r['LSTM_conditions']} | {r['POD_RECON_NO_INCREASE_met']}/{r['POD_conditions']} |")
        lines += ['', '“未增加”的分母是模型／观测条件，不是新嵌入次数；不据此估计密钥稳定性的二项区间。正负差均按同一未修改参照报告，不能以平均改善掩盖某些条件退化。完整输出保持、原模型误差、局部最大输出差、实际传感器修改和各掩膜结果见[weekly_comparison.csv](weekly_comparison.csv)、[weekly_conditions.csv](weekly_conditions.csv)。误报来源保留52周试段或完整364周的差异。', '',
                  '## 5. 根据结果安排补充验证', '',
                  '本节为具体安排，尚未执行新嵌入／推理；完整候选、选择规则和停止条件见[validation_plan.json](validation_plan.json)。', '',
                  '| 优先级 | 候选与用途 | 补什么、如何确定数量 |','|---|---|---|',
                  '| P1 | '+', '.join(plan['items'][0]['candidates'])+'；DHW关键风险集合，另检MHW结构／成员 | 在2022新年度宿主先做固定59组新密钥／消息，目标为零失败时单侧95%上界≤5%；这只是候选研究精度，不是业务要求。检测负例另设检验族 |',
                  '| P2 | HGW128、QIM0.006的64bit消息条件 | 各30组新宿主配对消息，检验事件结构／起止和DHW风险判断失败是否重现，保留强度、事件与局部失败，不以低失败率认证为目标 |',
                  '| P3 | 周AK p016、HGW p031、GAHSW64 | 先补各30次新周嵌入的变异，固定已有模型／掩膜；神经推理用CUDA。确定真实退化要求后再设计对应验证数量 |',
                  '| 并行 | MHW、DHW、重建实际用途 | 核实必需结果、容差和来源；尚未联系外部人员，不把研究设定当业务验收 |','',
                  '2022为现有评价结束后第一个完整年度；本地2022—2025日文件已存在。原始资料已做过导入／质量审查，2023还检查过极值，故不能称原始数据完全未接触。现有核心提取与水印评分截至2021；执行前仍须审计全部实验使用史及输入质量。2022用于新时段检查；若要主张跨年稳定，应预先选2022—2025连续年度面板并逐年报告，不能按结果挑年份。保留2021上下文和2023后续信息，截断事件单列。', '',
                  '在独立、同分布且固定宿主／生成规则的二项试验假设下，零失败设计需要59次才能使单侧95%上界≤5%，299次才能≤1%；这来自[NIST精确二项区间](https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbici.htm)对应的零失败公式。发生失败仍按预设总数报告区间；不能边做边加到通过。若目标是多项联合保证，预先定义联合失败／检验族，不把逐项95%区间冒充同时保证。', '',
                  '## 6. 复算与证据边界', '',
                  '运行：`.venv/bin/python scripts/rp1/evaluate_use_cases_v3.py --output results/NEW_DIRECTORY`。结果写入新目录，旧报告、成品和冻结源码不变。输入／输出摘要与环境见[provenance.json](provenance.json)、[verification.json](verification.json)。该验证覆盖聚合及判定规则，不替代原始科学计算的独立实现复核。']
        (self.out/'report.md').write_text('\n'.join(lines)+'\n')

    def run(self):
        self.out.mkdir()
        dump(self.out/'status.json',dict(status='RUNNING',started_utc=datetime.now(timezone.utc).isoformat()))
        try:
            dump(self.out/'requirements.json',self.cfg)
            daily,summary=self.daily();weekly=self.weekly();coverage=self.coverage();plan=self.plan(daily,summary,weekly)
            self.report(daily,summary,weekly,coverage,plan)
            for path,digest in self.sources.items():
                if sha(ROOT/path)!=digest:raise ValueError(f'Source changed: {path}')
            checks=dict(daily_rows=len(daily),daily_verdicts=len(daily)*7,daily_summary_rows=len(summary),weekly_configs=len(weekly),
                        weekly_conditions=304,methods=len(coverage),daily_config_coverage=len(self.daily_meta),weekly_config_coverage=len(self.weekly_meta))
            dump(self.out/'provenance.json',dict(source_sha256=self.sources,python=platform.python_version(),numpy=np.__version__,
                                                analysis='saved metrics aggregation; no new neural inference, embedding or claim of untouched validation data'))
            dump(self.out/'verification.json',dict(status='PASS',checks=checks,output_sha256={p.name:sha(p) for p in self.out.iterdir() if p.is_file() and p.name!='status.json'},
                                                    sources_rechecked=True,scope='source identity and aggregation invariants; unit tests recorded separately'))
            dump(self.out/'status.json',dict(status='COMPLETE',completed_utc=datetime.now(timezone.utc).isoformat(),**checks))
            print(json.dumps(checks));print('COMPLETE',self.out)
        except Exception as e:
            dump(self.out/'status.json',dict(status='FAILED',error=str(e)));raise


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);a=ap.parse_args()
    Analysis(Path(a.output)).run()
