"""Read-only evidence synthesis: no watermark execution, inference, training or ranking.
Run from any directory. Output: reports/rp1_protection_utility_master_v1.
"""
from pathlib import Path
import csv, json, hashlib, math, copy, statistics, html, zipfile
from collections import defaultdict, Counter

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_protection_utility_master_v1'
SOURCES={}; CHECKS=[]; MASTER=[]; PRODUCTS=[]; SCIENCE=[]; STATS=[]; ATTACKS=[]; REGISTER=[]
NA='未测'; SCI_IDS={'D04','D07','D09','D10','D13','D14','D18','D19','D20','D21','D22','D25'}
PRESENCE={'AK','TabularMark','B2Mark','PKF','MomentCorr'}

def loadtext(path):
    p=ROOT/path; data=p.read_bytes(); SOURCES[str(path)]=hashlib.sha256(data).hexdigest(); return data.decode('utf-8-sig')
def js(path): return json.loads(loadtext(path))
def csvread(path): return list(csv.DictReader(loadtext(path).splitlines()))
def dump(name,data): (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def writecsv(name,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def pack(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def shaobj(x):return hashlib.sha256(pack(x).encode()).hexdigest()
def check(name,passed,detail=''):
    CHECKS.append(dict(check=name,passed=bool(passed),detail=detail))
    if not passed:raise AssertionError((name,detail))
def finite(v):return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)
def avg(values):
    vs=[float(v) for v in values if finite(v)];return statistics.mean(vs) if vs else ''
def extent(values):
    vs=[float(v) for v in values if finite(v)];return (min(vs),max(vs)) if vs else ('','')
def get(x,path,default=None):
    if not path:return x
    if not isinstance(x,dict):return default
    # Scientific field names can contain dots, e.g. PM2.5.
    for key in sorted(x,key=lambda k:len(str(k)),reverse=True):
        if path==key:return x[key]
        if path.startswith(str(key)+'.'):return get(x[key],path[len(str(key))+1:],default)
    return default
def shortparams(params):
    xs=params if isinstance(params,list) else [dict(p=params)]
    terms={}
    for x in xs:
        if not isinstance(x,dict):continue
        for k,v in x.get('p',x).items():
            if isinstance(v,(int,float,bool)) or (isinstance(v,str) and len(v)<45):terms[k]=v
    return '; '.join(f'{k}={v}' for k,v in terms.items())

def blank(d,m,name,kind,origin,pname='',pval='',params=None,inputhash='',shape=None,bits='',export=''):
    params=params if params is not None else {}
    identity=[d,m,pname,pval,params,inputhash,shape,bits,export]
    rid=f'{d}-{m}-{shaobj(identity)[:10]}'
    return dict(config_id=rid,dataset=d,dataset_name=name,method=m,function=kind,row_type='配置',origin=origin,
        parameter=pname or '',parameter_value=pval if pval is not None else '',parameter_summary=shortparams(params),parameters_json=pack(params),
        input_shape=pack(shape) if shape is not None else '',input_sha256=inputhash,message_bits=bits,export_policy=export,
        original_required='',repeat_count=0,clean_status=NA,clean_BER_mean='',clean_BER_min='',clean_BER_max='',
        detection_status='共同ROC-AUC未整理',positive_accept_count='',detection_evaluated_repeats='',wrong_key_false_count='',wrong_key_trials='',unmarked_accept_count='',
        total_NRMSE_input='',total_NRMSE_input_min='',total_NRMSE_input_max='',total_mean_shift_scaled_input='',total_variance_shift_scaled_input='',total_modified_percent_input='',
        total_NRMSE_validation='',total_mean_shift_scaled_validation='',total_variance_shift_scaled_validation='',total_modified_percent_validation='',statistics_status=NA,
        ML_status=NA,ML_model='既有冻结模型',ML_metric='',ML_change_mean='',ML_change_min='',ML_change_max='',ML_baseline_mean='',ML_final_mean='',ML_scoring_scope='',
        science_status='尚未定义该数据集科学任务' if d not in SCI_IDS else NA,science_summary='',
        attack_status=NA,attack_matching='',attack_conditions=0,attack_observations=0,decoder_errors=0,unsupported_planned_points=0,
        delete50_BER_mean='',update50_BER_mean='',replace50_BER_mean='',zero50_BER_mean='',multifaceted50_BER_mean='',
        paper_status='',supported_statement='',limitations='',gap_codes='',sources='')

def artifact_hash(c):
    h=c.get('artifact_sha256',c.get('candidate_sha256',''))
    return h.get('candidate.npz','') if isinstance(h,dict) else h

def product(row,c,source):
    path=c.get('saved_product','');h=artifact_hash(c)
    if not path:return
    if '/' not in path:path=str(Path(source).parent/path)
    PRODUCTS.append(dict(config_id=row['config_id'],repeat=c.get('repeat',''),saved_product=path,artifact_sha256=h,
                         input_sha256=row['input_sha256'],source=source,exists=(ROOT/path).is_file()))

def set_clean(row,records):
    vals=[get(c,'decoded.ber') for c in records];vals=[v for v in vals if finite(v)]
    row['repeat_count']=len(records)
    if vals:
        row.update(clean_BER_mean=avg(vals),clean_BER_min=min(vals),clean_BER_max=max(vals))
        row['clean_status']='3份消息完整恢复' if len(vals)==3 and max(vals)==0 else ('已测含恢复失败' if max(vals)>0 else '已测恢复成功但不足3份')
    else:row['clean_status']='缺少可用解码结果'

def add_stats(row,checks,source):
    per=defaultdict(list)
    for c in checks:
        sd=c.get('distortion',{}).get('training_std',[])
        for key,scope,suffix in [('input_statistics','嵌入输入','input'),('validation_statistics','完整验证范围','validation')]:
            st=[s for s in c.get(key,[]) if s['comparison']=='total']
            if not st:continue
            check('total_statistics_fields_'+row['config_id']+scope+str(c['repeat']),len(st)==len(sd) and all(s>0 for s in sd))
            nrmse=math.sqrt(avg([(s['rmse']/scale)**2 for s,scale in zip(st,sd)]))
            values=dict(NRMSE=nrmse,mean_shift_scaled=avg([abs(s['mean_change'])/scale for s,scale in zip(st,sd)]),
                        variance_shift_scaled=avg([abs(s['variance_change'])/scale**2 for s,scale in zip(st,sd)]),
                        modified_percent=100*avg([s['modified_fraction'] for s in st]))
            per[suffix].append(values)
            for i,s in enumerate(st):
                STATS.append(dict(config_id=row['config_id'],repeat=c['repeat'],scope=scope,training_std=sd[i],**s,source=source))
        if not per.get('input') and finite(c.get('total_nrmse')):
            per['input'].append(dict(NRMSE=c['total_nrmse'],modified_percent=100*c['total_modified_fraction'] if finite(c.get('total_modified_fraction')) else '',mean_shift_scaled='',variance_shift_scaled=''))
    for suffix,vs in per.items():
        for field in ['NRMSE','mean_shift_scaled','variance_shift_scaled','modified_percent']:
            row[f'total_{field}_{suffix}']=avg([x[field] for x in vs])
        if suffix=='input':row['total_NRMSE_input_min'],row['total_NRMSE_input_max']=extent([x['NRMSE'] for x in vs])
    row['statistics_status']='总影响数值及统计量齐全' if per.get('validation') else ('仅有输入总失真；字段统计未汇总' if per.get('input') else NA)

def simple_distortion(row,recs):
    nr=[c.get('total_nrmse',c.get('total_normalized_rmse')) for c in recs]
    row['total_NRMSE_input']=avg(nr);row['total_NRMSE_input_min'],row['total_NRMSE_input_max']=extent(nr)
    row['total_modified_percent_input']=100*avg([c['total_modified_fraction'] for c in recs if finite(c.get('total_modified_fraction'))]) if any(finite(c.get('total_modified_fraction')) for c in recs) else ''
    if row['total_NRMSE_input']!='':row['statistics_status']='仅有输入总失真；字段统计未汇总'

def set_task(row,ts,source,model='既有冻结模型'):
    if row['dataset']=='D22':row.update(ML_status='剔除：两个现有模型均有类别零召回',ML_model='不采用现有Gas模型');return
    if row['dataset'] in {'D04','D25'}:row['ML_status']='不适用：采用科学主任务';return
    ts=[t for t in ts if t and finite(t.get('primary'))]
    if not ts:return
    vals=[t['primary'] for t in ts];metric=ts[0]['primary_metric']
    check('task_metric_uniform_'+row['config_id'],len({t['primary_metric'] for t in ts})==1)
    before=[t.get('reference_metrics',{}) for t in ts];after=[t.get('marked_metrics',{}) for t in ts]
    mk='macro_f1' if metric=='macro_f1_drop_pp' else ts[0].get('source_metric','rmse')
    row.update(ML_status='已有总影响评分',ML_model=model,ML_metric=metric,ML_change_mean=avg(vals),ML_change_min=min(vals),ML_change_max=max(vals),
               ML_baseline_mean=avg([t.get(mk) for t in before]),ML_final_mean=avg([t.get(mk) for t in after]),
               ML_scoring_scope='固定模型完整验证评分；scored_entries可能为概率元素数，不等于记录数')

SCI_SPEC={
'D04':[('task.marked_metrics.mhw_membership_changed_fraction','MHW成员改变比例','比例'),('task.marked_metrics.dhw_change_rmse_C_weeks','DHW变化RMSE','℃·周')],
'D07':[('science.speed.rmse','速度变化RMSE','源速度单位'),('science.divergence.rmse','散度变化RMSE','源离散坐标单位')],
'D09':[('science.unmetered_energy_delta.rms','分表外电量差RMS','Wh')],
'D10':[('science.PM2.5__daily_mean_delta.rms','PM2.5日均变化RMS','μg/m³'),('science.PM2.5__unique_peak_shift.different_records','唯一峰日期峰时改变数','天')],
'D13':[('science.water_binder_ratio_delta.rms','水胶比变化RMS','无量纲')],
'D14':[('science.acc_peak_frequency_delta.different_records','加速度主峰频率改变窗口数','窗口'),('science.acc_magnitude_rmse.mean','合加速度逐窗RMSE均值','g')],
'D18':[('science.temperature_increment.rmse','温度时间差变化RMSE','K')],
'D19':[('science.runoff_depth32_mm.rmse','32日径流深变化RMSE','mm'),('science.q_mean.rmse','窗口平均流量变化RMSE','mm/day')],
'D20':[('science.waveform.rmse','波形变化RMSE','mV'),('science.time_derivative.rmse','波形差分变化RMSE','mV/s')],
'D21':[('science.top20_overlap.mean','Top20平均重合率','比例'),('science.spearman_rank.mean','表达排序相关','相关系数')],
'D22':[('science.standardized_response_rmse.mean','标准化响应逐记录RMSE均值','训练标准差'),('science.delta_R_sensor_rank_loss.mean','响应排序平均损失','比例')],
'D25':[('science.all_interior.slope_degrees.rmse','坡度变化RMSE','度'),('science.all_interior.aspect_degrees.rmse','坡向变化RMSE','度')]
}

def flatten_nums(x,prefix=''):
    if isinstance(x,dict):
        for k,v in x.items():yield from flatten_nums(v,f'{prefix}.{k}' if prefix else k)
    elif finite(x):yield prefix,x

def add_science(row,checks,source):
    ds=row['dataset']; data=[]
    for c in checks:
        unit=dict(science=c.get('science',{}).get('total',{}),task=c.get('task',{}).get('total',{}))
        data.append(unit)
        for path,v in flatten_nums(unit['science']):
            SCIENCE.append(dict(config_id=row['config_id'],repeat=c['repeat'],metric_path='science.total.'+path,value=v,comparison='total',source=source))
        if ds=='D04':
            for path,v in flatten_nums(unit['task'].get('marked_metrics',{})):
                SCIENCE.append(dict(config_id=row['config_id'],repeat=c['repeat'],metric_path='task.total.marked_metrics.'+path,value=v,comparison='total',source=source))
    summary=[]
    for path,label,unit in SCI_SPEC.get(ds,[]):
        vs=[get(x,path) for x in data];vs=[v for v in vs if finite(v)]
        if vs:summary.append(dict(metric=label,mean=avg(vs),minimum=min(vs),maximum=max(vs),unit=unit,path=path,n=len(vs)))
    if summary:row.update(science_status='已有总影响评分',science_summary=pack(summary))


def zero_validation(c):
    z=dict(c.get('validation',{}))
    if 'false_families' in z:z.setdefault('wrong_family_false_count',z['false_families'])
    if 'total_families' in z:z.setdefault('wrong_family_count',z['total_families'])
    outcomes=c.get('outcomes',[])
    cases={o.get('case'):o for o in outcomes} if isinstance(outcomes,list) else outcomes
    for source,target in [('same_data','same_accepted'),('different_values_same_ids','other_accepted'),('one_cell_change','changed_cell_accepted')]:
        v=cases.get(source,c.get(source,{}))
        if 'accepted' in v:z.setdefault(target,v['accepted'])
    if 'calibrated_positive_accepted' in c:z['same_accepted']=c['calibrated_positive_accepted']
    wrong=[o for o in outcomes if isinstance(o,dict) and str(o.get('case','')).startswith('wrong_key')] if isinstance(outcomes,list) else []
    if wrong:
        z.setdefault('wrong_family_false_count',sum(o.get('accepted') is True for o in wrong));z.setdefault('wrong_family_count',len(wrong))
    return z

def canonical_params(row,params):
    row['parameters_json']=pack(params);row['parameter_summary']=shortparams(params)

def register_products(row,recs,source):
    for i,c in enumerate(recs):product(row,dict(c,repeat=c.get('repeat',i)),source)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cov=csvread('reports/rp1_conditional_comparison_v3/experiment1_compatibility_all.csv')
    selected=js('configs/rp1/minimum_budget_v1/selected_configurations.json')['configurations'];reg={(x['dataset'],x['method']):x for x in selected}
    pindex={}; by_value={}; use_refs={}; extras=[]
    ml_current={(x['dataset'],x['method']):x for x in csvread('reports/rp1_ppt_results_revision_v2/machine_learning_total_effect.csv')}
    for cr in cov:
        if cr['status']!='saved_BER_zero':continue
        d,m=cr['dataset'],cr['method'];g=reg[d,m];src=cr['source'];u=js(src);use_refs[d,m]=src
        row=blank(d,m,cr['dataset_name'],'消息/指纹','当前选定',u.get('parameter'),u.get('parameter_value'),u['parameters'],u['input_sha256'],u['input_shape'],u['message_bits'],u['export_policy'])
        row['original_required']=u.get('original_required');checks=u['checks'];row.update(repeat_count=len(checks),clean_status='3份消息完整恢复',clean_BER_mean=0,clean_BER_min=0,clean_BER_max=float(cr['BER_max']))
        check('selected_input_'+row['config_id'],all(c['distortion']['physical_input_sha256']==u['input_sha256'] for c in checks) and (not g['input_sha256'] or u['input_sha256']==g['input_sha256']))
        check('selected_products_'+row['config_id'],[(c['saved_product'],artifact_hash(c)) for c in checks]==[(c['saved_product'],artifact_hash(c)) for c in g['configurations']])
        check('clean_three_'+row['config_id'],len(checks)==3 and float(cr['BER_max'])==0)
        add_stats(row,checks,src);set_task(row,[c['task']['total'] for c in checks],src);add_science(row,checks,src);register_products(row,checks,src)
        if d=='D12':
            sp=f'results/rp1_recovery_evaluation_v1/supplement/{d}/{m}/record.json';su=js(sp);sc=su['checks']
            check('Shuttle_product_match_'+row['config_id'],[(c['saved_product'],c['candidate_sha256']) for c in sc]==[(c['saved_product'],c['artifact_sha256']) for c in checks])
            ts=[]
            for c in sc:
                z=c['comparisons']['total'];ts.append(dict(primary=z['macro_f1_drop_pp'],primary_metric='macro_f1_drop_pp',reference_metrics=z['reference'],marked_metrics=z['watermarked']))
                check('Shuttle_nonzero_recall_'+row['config_id']+str(c['repeat']),not z['reference']['zero_recall_classes'])
            set_task(row,ts,sp,'ExtraTrees；替换旧Ridge');row['limitations']='少数类仅4/2个验证样本；原任务知情嵌入未按替代模型重新优化。';row['sources']=src+';'+sp
        else:row['sources']=src
        if (d,m) in ml_current:check('ML_total_matches_v2_'+row['config_id'],math.isclose(row['ML_change_mean'],float(ml_current[d,m]['mean_task_change']),abs_tol=1e-9))
        MASTER.append(row);pindex[d,m]=row;by_value[d,m,str(g.get('selected_value'))]=row
        # Include the prior successful upper parameter if distinct; use saved upper task on those exact products.
        if g.get('baseline_value')!=g.get('selected_value'):
            bs=g['baseline_summary'];base=js(bs);bc=base['checks'];audit=js(f'results/rp1_minimum_budget_v1/pairs/{d}/{m}/audit.json');pars=copy.deepcopy(audit['baseline_parameters'])
            for item in pars:
                if g['parameter'] in item.get('p',{}):item['p'][g['parameter']]=g['baseline_value']
            er=blank(d,m,cr['dataset_name'],'消息/指纹','既有参数上界',g['parameter'],g['baseline_value'],pars,u['input_sha256'],u['input_shape'],u['message_bits'],u['export_policy'])
            er['original_required']=u.get('original_required');set_clean(er,bc);simple_distortion(er,bc)
            if d=='D12':er['ML_status']='旧模型剔除；该参数缺ExtraTrees同成品评分'
            else:set_task(er,[c['upper_task']['total'] for c in checks],src)
            if d=='D04':add_science(er,[dict(repeat=c['repeat'],task=c['upper_task']) for c in checks],src)
            elif all(c['same_as_upper'] for c in checks):
                add_science(er,checks,src);er['limitations']='与当前参数成品数组完全相同，复用对应科学评分；不是独立样本。'
            er['sources']=bs+';'+src;register_products(er,bc,bs);MASTER.append(er);by_value[d,m,str(g['baseline_value'])]=er
        if g.get('new_search_summary'):
            ss=g['new_search_summary'];search=js(ss)
            for trial in search.get('trials',[]):
                val=trial['value'];key=(d,m,str(val))
                if key in by_value:continue
                records=trial['checks'];pars=copy.deepcopy(u['parameters'])
                for item in pars:
                    if g['parameter'] in item.get('p',{}):item['p'][g['parameter']]=val
                if records and records[0].get('parameters_after'):pars=records[0]['parameters_after']
                er=blank(d,m,cr['dataset_name'],'消息/指纹','既有参数搜索',g['parameter'],val,pars,u['input_sha256'],u['input_shape'],u['message_bits'],u['export_policy'])
                er['original_required']=u.get('original_required');set_clean(er,records);simple_distortion(er,records);er['sources']=ss
                er['limitations']='参数搜索记录；失败点可能首份失败即停止，不是三次完整重复。'
                if er['clean_BER_max']!='' and er['clean_BER_max']>0:
                    er['ML_status']='未测：该配置已无攻击恢复失败';er['science_status']='未测：该配置已无攻击恢复失败'
                elif d=='D22':er['ML_status']='剔除：两个现有模型均有类别零召回'
                register_products(er,records,ss);MASTER.append(er);by_value[key]=er
    check('selected_count',len(pindex)==529)
    # Additional Shehab intermediate parameters are actual saved configurations, not separate copies of endpoints.
    proto=js('results/rp1_shehab_parameter_extension_v2/protocol.json')
    sheprod=csvread('reports/rp1_shehab_parameter_extension_v2/product_metrics.csv')
    for val in proto['new_parameters']:
        curr=pindex['D24','Shehab'];pars=json.loads(curr['parameters_json'])
        for item in pars:item.get('p',{}).update(budget_training_sd_fraction=val)
        er=blank('D24','Shehab','Forest CoverType','消息/指纹','既有Shehab五点扩展','budget_training_sd_fraction',val,pars,proto['input_sha256'],proto['input_shape'],64,proto['export'])
        rs=[]
        for i in range(3):
            src=f'results/rp1_shehab_parameter_extension_v2/p{val}/r{i}/record.json';c=js(src);rs.append(c);product(er,c,src)
        set_clean(er,rs);simple_distortion(er,rs)
        pp=[p for p in sheprod if float(p['parameter'])==val]
        er.update(ML_status='已有总影响评分',ML_model='既有Forest多项逻辑回归',ML_metric='macro_f1_drop_pp',ML_change_mean=avg([float(p['macro_f1_drop_pp']) for p in pp]),ML_change_min=min(float(p['macro_f1_drop_pp']) for p in pp),ML_change_max=max(float(p['macro_f1_drop_pp']) for p in pp),ML_scoring_scope='完整验证集87151条',sources='reports/rp1_shehab_parameter_extension_v2/product_metrics.csv;results/rp1_shehab_parameter_extension_v2/protocol.json')
        MASTER.append(er);by_value['D24','Shehab',str(val)]=er
    # Match Forest attacks through input hash, payload, selected/upper parameter and the product registry used by the runner.
    apar=csvread('reports/rp1_conditional_comparison_v3/experiment3_parameters_all.csv')
    arows=csvread('reports/rp1_recovery_evaluation_v1/robustness_summary.csv')
    unsupported=csvread('reports/rp1_recovery_evaluation_v1/robustness_unsupported.csv')
    amap={}
    loadtext('scripts/rp1/recovery_robustness_v1.py');loadtext('scripts/rp1/recovery_use_update_v1.py')
    for ar in apar:
        m=ar['method'];g=reg['D24',m];val=g['selected_value'] if ar['configuration']=='selected' else g['baseline_value'];r=by_value['D24',m,str(val)]
        check('attack_input_'+r['config_id']+ar['configuration'],r['input_sha256']==ar['input_sha256'] and float(r['message_bits'])==float(ar['message_bits']))
        # Reconfirm frozen robustness metadata; selected registry/base source supplies exact products.
        rr=js(ar['source']);check('attack_registry_'+r['config_id'],rr['input_sha256']==r['input_sha256'] and rr['selected_value']==g['selected_value'])
        amap[m,ar['configuration']]=r
        r['attack_matching']='输入哈希/载荷/参数一致；按冻结攻击程序追溯选定或上界成品登记（攻击逐条未存成品哈希）'
        r['sources']+=';'+ar['source']
    for a in arows:
        r=amap[a['method'],a['configuration']]
        if a['attack']=='none':continue
        ATTACKS.append(dict(config_id=r['config_id'],dataset='D24',method=r['method'],parameter=r['parameter'],parameter_value=r['parameter_value'],attack=a['attack'],level_percent=float(a['level']),observations=int(a['observations']),BER_mean=float(a['BER_mean']) if a['BER_mean'] else '',BER_min=float(a['BER_min']) if a['BER_min'] else '',BER_max=float(a['BER_max']) if a['BER_max'] else '',BER_defined_observations=int(a['BER_defined_observations']),decoder_failures=round(float(a['decoder_failure_fraction'])*int(a['observations'])),source='reports/rp1_recovery_evaluation_v1/robustness_summary.csv'))
    for a in unsupported:
        amap[a['method'],a['configuration']]['unsupported_planned_points']+=int(a['planned_points'])
    ext=csvread('reports/rp1_shehab_parameter_extension_v2/attack_summary.csv')
    for a in ext:
        val=float(a['parameter'])
        if val not in proto['new_parameters']:continue # reused endpoints are not counted twice
        r=by_value['D24','Shehab',str(val)];r['attack_matching']='五点协议输入哈希和参数一致；独立参数目录中的成品与攻击记录对应'
        ATTACKS.append(dict(config_id=r['config_id'],dataset='D24',method='Shehab',parameter=r['parameter'],parameter_value=val,attack=a['attack'],level_percent=float(a['level']),observations=90,BER_mean=float(a['mean_ber']),BER_min=float(a.get('min_ber',0)),BER_max=float(a.get('max_ber',0)),BER_defined_observations=90,decoder_failures=0,source='reports/rp1_shehab_parameter_extension_v2/attack_summary.csv'))
    groups=defaultdict(list)
    for a in ATTACKS:groups[a['config_id']].append(a)
    for r in MASTER:
        aa=groups[r['config_id']]
        if aa:
            r.update(attack_status='已有同配置攻击记录',attack_conditions=len(aa),attack_observations=sum(a['observations'] for a in aa),decoder_errors=sum(a['decoder_failures'] for a in aa))
            for a in aa:
                if a['level_percent']==50:r[a['attack']+'50_BER_mean']=a['BER_mean']
    check('attack_no_duplicates',len({(a['config_id'],a['attack'],a['level_percent']) for a in ATTACKS})==len(ATTACKS))
    # Presence and zero methods retain their own interface and historical protocol; no BER is invented.
    em={(x['dataset'],x['method']):x for x in csvread('reports/rp1_metrics_presentation_v2/embedding_main.csv')}
    zz={(x['dataset'],x['method']):x for x in csvread('reports/rp1_metrics_presentation_v2/zero_watermark_coverage.csv')}
    for cr in cov:
        if cr['status']=='saved_BER_zero':continue
        d,m=cr['dataset'],cr['method'];kind='存在性检测' if m in PRESENCE else ('零水印' if (d,m) in zz else '消息/指纹')
        if cr['status']=='input_incompatible':
            row=blank(d,m,cr['dataset_name'],kind,'登记缺项');row.update(row_type='登记缺项（不是已完成配置）',clean_status='当前输入/实现不兼容',paper_status='可报告适用边界',limitations=cr['reason'],sources=cr.get('source',''),parameter_summary=cr.get('cell',''))
            REGISTER.append(row);continue
        registry=zz[d,m] if kind=='零水印' else em[d,m]
        refs=json.loads(registry.get('source_records','[]'));rs=[]
        for src in refs:
            if (ROOT/src).exists():rs.append(js(src))
        first=rs[0] if rs else {}
        params=first.get('method_parameters',first.get('parameters',{}));shape=first.get('source_support_shape',first.get('source_shape',first.get('shape')))
        if not params and rs:
            params={'frozen_protocol_sha256':first.get('protocol_sha256',first.get('configuration_sha256','')),'parameter_metadata':'具体数值参数未写入成品记录；以冻结协议和源码为准，未另行猜测'}
        if kind=='零水印' and refs:
            cp=str(Path(refs[0]).parent/'certificate.json')
            if (ROOT/cp).is_file():
                cert=js(cp)
                allowed=['version','shape','original_shape','quantum','length','information_bits','coded_bits','block_bits','cyclic_generator','rsd_c','rsd_delta','character_encoding','protocol','registry','adaptation']
                params.update({k:cert[k] for k in allowed if k in cert})
                shape=cert.get('shape',cert.get('original_shape',shape))
        ih=first.get('data_hash',first.get('physical_input_sha256',''))
        row=blank(d,m,cr['dataset_name'],kind,'功能专项既有记录',params=params,inputhash=ih,shape=shape,bits=registry.get('information_bits',''))
        row.update(repeat_count=len(rs),sources=';'.join(refs),clean_status='BER不适用',original_required=registry.get('original_required',''),detection_status='沿用各自冻结核验协议；不能当成统一AUC',parameter_summary=shortparams(params) or '冻结专项协议，详见来源')
        vals=[]
        if kind=='存在性检测':
            simple_distortion(row,rs)
            ds=[c.get('detection_validation',c.get('validation',{})) for c in rs]
            row['positive_accept_count']=sum(z.get('positive_accepted') is True for z in ds)
            row['detection_evaluated_repeats']=sum('positive_accepted' in z for z in ds)
            row['wrong_key_false_count']=sum(z.get('false_families',0) for z in ds)
            row['wrong_key_trials']=sum(z.get('families',0) for z in ds)
            row['unmarked_accept_count']=sum(z.get('unmarked_correct_key_accepted') is True for z in ds)
            row['ML_status']='原生批次用途未能提取总影响'
            metric=registry.get('task_metric','');raw=json.loads(registry.get('raw_task') or '[]');marked=json.loads(registry.get('watermarked_task') or '[]')
            if d=='D22':row['ML_status']='剔除：两个现有模型均有类别零召回'
            elif d=='D12':row['ML_status']='旧Ridge剔除；该专项成品的ExtraTrees记录需另核对'
            elif raw and len(raw)==len(marked) and all(finite(x) for x in raw+marked):
                if metric=='macro_f1':changes=[100*(a-b) for a,b in zip(raw,marked)];met='macro_f1_drop_pp'
                elif metric=='rmse' and all(a!=0 for a in raw):changes=[100*(b-a)/a for a,b in zip(raw,marked)];met='rmse_relative_increase_percent'
                else:changes=[];met=metric
                if changes:
                    row.update(ML_status='专项批次已有原始到成品总影响',ML_metric=met,ML_change_mean=avg(changes),ML_change_min=min(changes),ML_change_max=max(changes),ML_baseline_mean=avg(raw),ML_final_mean=avg(marked),ML_scoring_scope='专项原生批次评分范围；不同于当前消息配置，详见来源')
                elif d in {'D04','D25'}:
                    row['ML_status']='不适用：采用科学主任务';row['science_status']='专项批次已有原始到成品总影响';row['science_summary']=pack([dict(metric=metric,mean=avg(marked),minimum=min(marked),maximum=max(marked),unit='比例' if d=='D04' else '度',n=len(marked))])
            row['limitations']='当前接口仅分数；B2Mark未启用追踪。负例计数是固定成品条件诊断，非总体误报率。'
            for src,c in zip(refs,rs):
                artifacts=c.get('artifacts',{})
                if isinstance(artifacts,dict):
                    for path,h in artifacts.items():
                        if path.endswith('candidate.npz'):product(row,dict(saved_product=path,artifact_sha256=h,repeat=c.get('repeat')),src)
        else:
            ds=[zero_validation(c) for c in rs]
            row['positive_accept_count']=sum(z.get('same_accepted') is True for z in ds);row['detection_evaluated_repeats']=sum('same_accepted' in z for z in ds)
            row['wrong_key_false_count']=sum(z.get('wrong_family_false_count',0) for z in ds) if any('wrong_family_count' in z for z in ds) else '';row['wrong_key_trials']=sum(z.get('wrong_family_count',0) for z in ds) if any('wrong_family_count' in z for z in ds) else ''
            row['unmarked_accept_count']='不适用；不同内容误接受另见limitations'
            if rs and all(c.get('modified_cells')==0 for c in rs):
                row.update(total_NRMSE_input=0,total_modified_percent_input=0,statistics_status='登记操作未修改输入；不据此推断核验可靠',ML_status='数据未修改，任务不变属机制性质，不参加ML方法排名',science_status='数据未修改，不单列任务保持实验')
            row['limitations']=f"专项登记状态={registry['status']}；不同内容误接受={sum(z.get('other_accepted') is True for z in ds)}/{sum('other_accepted' in z for z in ds)}；单元改动后接受={sum(z.get('changed_cell_accepted') is True for z in ds)}/{sum('changed_cell_accepted' in z for z in ds)}；来源核验与脆弱完整性须分组。"
            if not rs:
                row['clean_status']='编码退化或记录缺项；不能记为成功'
                row['row_type']='专项登记缺项（无成品证据）'
        MASTER.append(row)
    # Every row gets an explicit claim scope and missingness; blank numeric cells never mean zero.
    for r in MASTER:
        gaps=[]
        if r['function']=='消息/指纹':
            failed=finite(r['clean_BER_max']) and r['clean_BER_max']>0
            if failed:
                r['paper_status']='可写失败边界；不可作有效水印推荐';r['supported_statement']='在所列输入、参数及已执行凭据上，无攻击恢复存在错误。'
            elif r['clean_status']=='3份消息完整恢复':
                r['paper_status']='可写限定配置结果'
                r['supported_statement']='三份既有凭据均完整恢复；用途仅限所列模型/科学指标和评分范围。'
                if r['attack_observations']:r['supported_statement']+='可报告所列攻击类型和强度下的BER。'
                if r['unsupported_planned_points']:gaps.append('G-RECEIVER-UNSUPPORTED')
                if not r['attack_observations']:gaps.append('G-ATTACK')
            else:r['paper_status']='仅作现有证据记录'
            if r['ML_status']==NA:gaps.append('G-TASK-SCORE')
            if r['dataset']=='D22':gaps.append('G-GAS-EXCLUDED')
            if r['science_status']==NA and not failed:gaps.append('G-SCI-SCORE')
            if r['statistics_status']!='总影响数值及统计量齐全' and not failed:gaps.append('G-STATS-SUMMARY')
            r['detection_status']='消息BER已有；同配置身份检测负例未统一，BER=0不代表误报合格'
        else:
            r['paper_status']='可写专项核验结果；暂不可与消息型作总排名'
            r['supported_statement']='仅报告该冻结协议的正确凭据与负例观察；不推断统一检测性能。'
            gaps.append('G-DETECTION' if r['function']=='存在性检测' else 'G-ZERO')
        r['gap_codes']=';'.join(gaps)
    allrows=sorted(MASTER+REGISTER,key=lambda r:(r['dataset'],r['method'],r['origin'],str(r['parameter_value'])))
    old_stats={(r['dataset'],r['method'],r['scope']):r for r in csvread('reports/rp1_stage_results_review_v1/statistics_all_configurations.csv')}
    for r in allrows:
        if r['origin']=='当前选定':
            for scope,suffix in [('嵌入输入','input'),('完整验证范围','validation')]:
                reference=old_stats[r['dataset'],r['method'],scope]
                check('total_NRMSE_saved_table_'+r['config_id']+suffix,math.isclose(r['total_NRMSE_'+suffix],float(reference['total_NRMSE']),rel_tol=1e-9,abs_tol=1e-12))
    check('expected_attack_config_count',sum(bool(v) for v in groups.values())==28)
    check('expected_attack_observations',sum(a['observations'] for a in ATTACKS)==55800)
    check('expected_decoder_failures',sum(a['decoder_failures'] for a in ATTACKS)==180)
    check('unique_config_ids',len({r['config_id'] for r in allrows})==len(allrows))
    check('all_registered_pairs',len({(r['dataset'],r['method']) for r in allrows})==880)
    missing_products=[p for p in PRODUCTS if not p['exists']]
    print('Missing product links:',len(missing_products),[p['saved_product'] for p in missing_products[:5]])
    missing_ids={p['config_id'] for p in missing_products}
    for r in allrows:
        if r['config_id'] in missing_ids:
            r['limitations']+=' 部分成品文件当前缺失，只有历史评分记录；不能声称已核验现存成品。'
            r['gap_codes']+=';G-ARTIFACT'
    writecsv('missing_product_links.csv',missing_products)
    check('missing_products_explicit',all('G-ARTIFACT' in r['gap_codes'] for r in allrows if r['config_id'] in missing_ids))
    writecsv('results_master.csv',allrows);writecsv('product_links.csv',PRODUCTS);writecsv('science_total_details.csv',SCIENCE);writecsv('statistics_total_by_field.csv',STATS);writecsv('attacks_by_configuration.csv',ATTACKS)
    # Human-readable compact sheet: complete registry and all parameters in scope.
    labels={'config_id':'配置编号','dataset_name':'数据集','method':'方法','origin':'结果来源批次','parameter_summary':'参数设置','parameter':'变化参数','parameter_value':'参数值','input_shape':'嵌入输入形状','message_bits':'消息位数','repeat_count':'已测凭据数','clean_status':'无攻击结果','clean_BER_max':'无攻击BER最大值','total_NRMSE_input':'输入总NRMSE均值','total_mean_shift_scaled_input':'输入均值变化_训练标准差归一','total_variance_shift_scaled_input':'输入方差变化_训练方差归一','total_modified_percent_input':'输入修改比例百分数','ML_status':'机器学习状态','ML_model':'任务模型','ML_metric':'机器学习指标','ML_change_mean':'机器学习总变化均值','ML_change_min':'机器学习变化最小值','ML_change_max':'机器学习变化最大值','science_status':'科学计算状态','science_summary':'科学计算总变化','attack_status':'攻击结果状态','delete50_BER_mean':'删除50%_BER','update50_BER_mean':'更新50%_BER','zero50_BER_mean':'置零50%_BER','attack_observations':'攻击观测数','unsupported_planned_points':'计划但未执行攻击数','decoder_errors':'解码异常数','paper_status':'论文使用判断','gap_codes':'缺项编号','limitations':'适用限制','sources':'证据来源'}
    compact=[{lab:r.get(k,'') for k,lab in labels.items()} for r in allrows];writecsv('完整结果总表.csv',compact)
    summary=dict(status='ANALYZED',scope='22 datasets x40 registered implementations; current selected configs, saved minimum-budget trials/prior upper configs, Forest attack series and Shehab five-point extension; other historical independent-input batches are not silently pooled',
        total_rows=len(allrows),actual_configuration_rows=sum(r['row_type']=='配置' for r in MASTER),registry_only_rows=len(REGISTER)+sum(r['row_type']!='配置' for r in MASTER),registered_pairs=880,current_selected_message_configs=len(pindex),
        rows_by_origin=dict(Counter(r['origin'] for r in allrows)),current_ML_configs=sum(r['origin']=='当前选定' and r['ML_status']=='已有总影响评分' for r in allrows),
        current_science_configs=sum(r['origin']=='当前选定' and r['science_status']=='已有总影响评分' for r in allrows),
        attack_configurations=sum(bool(v) for v in groups.values()),attack_conditions=len(ATTACKS),attack_observations=sum(x['observations'] for x in ATTACKS),decoder_errors=sum(x['decoder_failures'] for x in ATTACKS),unsupported_planned_points=sum(r['unsupported_planned_points'] for r in allrows),
        clean_failure_configurations=sum(finite(r['clean_BER_max']) and r['clean_BER_max']>0 for r in MASTER),source_files=len(SOURCES),checks=len(CHECKS),new_experiments=0,new_inference=0,new_training=0,ranking_computed=False)
    dump('summary.json',summary);dump('verification.json',dict(passed=all(c['passed'] for c in CHECKS),checks=CHECKS));dump('source_manifest.json',SOURCES)
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
