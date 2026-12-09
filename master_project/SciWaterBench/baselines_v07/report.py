"""Assemble reports from completed new results; historical values are not reused."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
from owb.common import PROJECT,dump,sha
from .runner import OUT,read,savecsv

def table(rows,fields):
    lines=['| '+' | '.join(fields)+' |','|'+'|'.join(['---']*len(fields))+'|']
    for r in rows:
        vals=[]
        for k in fields:
            v=r.get(k,'N/A');vals.append(f'{v:.10g}' if isinstance(v,float) else str(v))
        lines.append('| '+' | '.join(vals)+' |')
    return '\n'.join(lines)+'\n'

def append(name,text):
    p=PROJECT/'docs'/name;s=p.read_text()
    # Report regeneration changes only this task's marked generated section.
    marker='\n<!-- GENERATED RESULTS v0.7 -->\n'
    prefix=s.split(marker)[0]
    prefix=prefix.replace('运行完成后由机器结果附加实际统计。本轮不授予CORE_READY。','实际统计见下方；本轮不授予CORE_READY。')
    prefix=prefix.replace('实际数字在运行完成后由结果生成。','实际统计见下方自动生成结果。')
    prefix=prefix.replace('全部构造与Level1/2完成后由机器结果附加。','全部五次构造与Level1/2已完成，结果如下。')
    p.write_text(prefix+marker+text)

def main():
    run=read('prepared.json');metrics=read('metrics_complete.json');dev=read('development_complete.json')
    tests=read('tests.json');isolation=read('isolation_tests.json');serialization=read('serialization.json');summary=metrics['summary']
    protected=read('protected_manifest.json');unchanged=all(sha(p)==h for p,h in protected.items())
    assert unchanged and tests['passed'] and isolation['passed'] and len(serialization)==7 and all(r['pass'] for r in serialization)
    assert all(.00095<=r['RMSE_C']<=.00105 and r['max_C']<=.01 for r in summary)
    assert sha(OUT/'preregistration.json')==run['preregistration_sha256']
    for name,digest in run['code_sha256'].items():assert sha(PROJECT/'baselines_v07'/name)==digest
    for c in run['conditions']:assert sha(c['candidate'])==c['npy_sha256'] and sha(c['netcdf'])==c['netcdf_sha256']
    audits=list((OUT/'access_audit').glob('*.audit.json'))
    assert len(audits)==45
    assert all(not json.loads(p.read_text())['violations'] and json.loads(p.read_text())['returncode']==0 for p in audits)
    positive=next(r for r in dev['rows'] if r['Method']=='AK' and r['Case']=='Positive')
    original=next(r for r in dev['rows'] if r['Method']=='AK' and r['Case']=='Original-fixed')
    wrong=next(r for r in dev['rows'] if r['Method']=='AK' and r['Case']=='Wrong-key' and r['key_identifier']=='0')
    akcondition=next(c for c in run['conditions'] if c['Method']=='AK')
    assert positive['n']==akcondition['extra']['selected'] and positive['n']==positive['m']
    assert original['m']==akcondition['extra']['original_matches']
    functional={'AK_positive':positive['native_accept'],'AK_Original_correct_reject':not original['native_accept'],
                'AK_wrong_key_smoke_reject':not wrong['native_accept']}
    dwrows=[r for r in dev['rows'] if r['Method']=='TemporalDWT-QIM']
    for r in dwrows:functional['DWT_'+r['Case']]=bool(r['native_accept']) if r['Case']=='Positive' else not r['native_accept']
    dump(OUT/'functional_gates.json',functional)
    # Mechanical historic schema check only; none of these rows are results of v0.7.
    schema={}
    for name in ['level1_metrics.csv','level2_metrics.csv','detection_metrics.csv','sdeim_deterministic.csv']:
        path=PROJECT/'results/mvp_v0.2.1'/name
        with path.open() as f:fields=next(csv.reader(f))
        assert 'Method' in fields;schema[name]={'columns':fields,'values_copied':False}
    dump(OUT/'historical_schema_compatibility.json',schema)
    longrows=[]
    def flatten(method,node,prefix=''):
        if isinstance(node,dict):
            for k,v in node.items():flatten(method,v,prefix+'.'+k if prefix else k)
        else:
            unit='dimensionless'
            if any(k in prefix for k in ['temporal_mean','std_difference','monthly_climatology']):unit='degC'
            if 'variance_difference' in prefix or 'power' in prefix:unit='degC^2'
            if 'PSD' in prefix:unit='degC^2 per cycles/week'
            if 'angle' in prefix:unit='degrees'
            if 'frequency' in prefix:unit='cycles/week'
            if 'singular_values' in prefix and 'relative' not in prefix:unit='degC (unscaled matrix singular value)'
            longrows.append({'Method':method,'Metric':prefix,'Value':node,'Unit':unit})
    for c in run['conditions']:flatten(c['Method'],read(c['Method']+'_level2.json'))
    savecsv('level2_metrics.csv',longrows)
    noise=[r for r in summary if r['Method'].startswith('MatchedNoise')];stats=[]
    for k in ['RMSE_C','max_C','POD300_projection_distance','POD300_max_angle_degrees','singular_relative_L2_change','CEV300_delta','CPQR_overlap']:
        a=np.array([r[k] for r in noise]);stats.append({'Metric':k,'mean':float(a.mean()),'SD_ddof1':float(a.std(ddof=1)),'min':float(a.min()),'max':float(a.max()),'n':5})
    savecsv('noise_variation.csv',stats)
    fields=['Method','RMSE_C','max_C','POD300_projection_distance','POD300_max_angle_degrees','singular_relative_L2_change','CEV300_delta','CPQR_overlap']
    ak=next(r for r in summary if r['Method']=='AK');dw=next(r for r in summary if r['Method']=='TemporalDWT-QIM')
    met=read('dataset_manifest.json')
    with (OUT/'AK_bit_perturbation.csv').open() as f:bitrows=list(csv.DictReader(f))
    aktext=f"\n运行完成。25 unit tests＋2 runtime access checks通过；7个完整候选序列化检查通过。\n\n实际scale={met['scale_factor']!r}（{met['scale_factor_dtype']}），offset={met['offset']}。选中γ={akcondition['config']['gamma']}、ξ=1、ν=1。\n\n"
    aktext+=table([ak],fields)+'\n'+table(bitrows,['bit_position','max_abs_Delta_packed','max_abs_Delta_SST_C','expected_abs_per_selected_mark_C','expected_RMSE_per_selected_mark_C','eligible_under_budget'])
    aktext+='\nNative功能样本：\n\n'+table([positive,original,wrong],['Case','key_identifier','n','m','match_fraction','score_z','native_p','native_accept'])
    aktext+=f"\n候选development threshold z={dev['candidate_threshold_z']:.17g}，原生alpha=0.01保持不变。\n\n"
    aktext+=table([{'Case':k,**v} for k,v in dev['distribution'].items()],['Case','n','mean','std','median','p95','max','native_accepts','candidate_accepts'])
    aktext+='\nG1/G2：PASS（明确的原算法重实现及OISST adapter，不声称原作者源码复刻）；G3a功能检查见functional_gates.json；G3b仅development，不是confirmatory；G4：matched。最终仍为已复现、预算匹配的candidate，不升级CORE_READY。\n'
    append('AK_OISST_Reproduction_v0.7.md',aktext)
    dwcondition=next(c for c in run['conditions'] if c['Method']=='TemporalDWT-QIM')
    append('TemporalDWT_QIM_Reproduction_v0.7.md',f"\n选定δ={dwcondition['config']['delta']:.17g}；预算matched，8项专属unit tests通过。\n\n"+table([dw],fields)+'\n'+table(dwrows,['Case','coded_BER','payload_BER','crc_pass','native_accept'])+'\n仅single-key功能结果；CRC不是正式ownership认证，G3b仍待独立校准/confirmatory。\n')
    append('MatchedNoise_Control_v0.7.md','\n5/5满足预算；4项专属unit tests及所有完整序列化检查通过。\n\n'+table(noise,fields)+'\n'+table(stats,['Metric','mean','SD_ddof1','min','max','n'])+'\n完整MAE、p95/p99、bias、area-weighted mean在level1_metrics.csv；全部均值/方差/climatology/ACF/spectrum/POD/CEV在各level2.json和level2_metrics.csv。没有detectability结果。\n')
    core='# OceanWaterBench Core Methods v0.7\n\n本轮结束于两个新watermark和五个noise realization的低成本复现。没有LSTM、attacks、Protocol B、Shehab、SISD适配或Full Core。\n\n'
    core+='## 可运行主表条件（能力清单，不是统一新benchmark排名）\n\n'
    core+=table([
        {'Method':'Original','Role':'control','Runnable':'yes','Budget':'exempt','Evidence':'fresh Original reference in v0.7'},
        {'Method':'SS','Role':'basic reference','Runnable':'yes','Budget':'historical matched','Evidence':'v0.2.1; schema only read this round'},
        {'Method':'QIM','Role':'basic reference','Runnable':'yes','Budget':'historical matched','Evidence':'v0.2.1; schema only read this round'},
        {'Method':'TemporalDWT-QIM','Role':'standard reference','Runnable':'yes','Budget':'matched','Evidence':'v0.7 functional; ownership pending'},
        {'Method':'AK','Role':'published numerical','Runnable':'yes','Budget':'matched','Evidence':'v0.7 native functional/development; confirmatory pending'},
        {'Method':'ST-Mark','Role':'published marine','Runnable':'yes','Budget':'historical matched','Evidence':'v0.4.4 conditional CORE_READY only'},
        {'Method':'SRP-WM','Role':'representation-aware','Runnable':'yes','Budget':'historical matched','Evidence':'v0.2.1; no new run/certification'},
        {'Method':'MatchedNoise','Role':'utility control','Runnable':'yes (5 streams)','Budget':'matched','Evidence':'v0.7 utility only'}],['Method','Role','Runnable','Budget','Evidence'])
    core+='\n合计8个主表方法/control类别=6个watermarks＋2个controls。若展开MatchedNoise的5次realizations，为12行条件；这不是12个方法。本轮实际新运行7行=AK+DWT+5noise，另fresh Original参考，共8个fresh POD/CPQR fits。V1只作ablation、POD-REF只作diagnostic，不计此8类。\n\n'
    core+='## 本轮Level1/Level2摘要\n\n'+table(summary,fields)
    core+='\nPOD distance=||V−UUᵀV||F/√300（projection distance）；主角使用奇异值，sign/rotation invariant。每个candidate独立重新拟合train mean/POD；CPQR使用前100 POD modes选择100 sensors，保持既有诊断定义。不存在LSTM fitted artifacts复用。CEV为累积奇异值平方能量比。五个noise realization的CPQR overlap不同，体现离散贪心sensor选择对微扰的敏感性；不能直接等同downstream损失或科学不可接受。\n\n'
    core+='## 停止与下一步\n\nAK faithful算法及DWT reference可运行但只有development证据，不扩大CORE_READY。建议下一次若授权，优先Shehab原生solver lock与synthetic reproduction；SISD仍先解决precision/error-margin，不自动启动OISST adaptation。Dual-WM/GAHSW/ANBW/FFADEW与原ST-Mark-DWT阻塞保持。\n\n全部详细机器结果在results/baselines_v0.7；旧代码/文档/结果受保护hash未变化。\n'
    (PROJECT/'docs/OceanWaterBench_Core_Methods_v0.7.md').write_text(core)
    dump(OUT/'final_checks.json',{'passed':bool(all(functional.values())),'unit_tests':tests['tests'],'runtime_access_tests':2,'serialization_conditions':7,
        'isolated_real_detection_calls':len(audits),'protected_files_unchanged':len(protected),'all_budgets_matched':True,
        'preregistration_unchanged':True,'implementation_frozen_during_run':True,'candidate_checksums_verified':True,'functional_gates':functional,'lstm_trainings':0,
        'attacks':0,'protocol_B':0,'confirmatory':False,'main_condition_categories':8,'expanded_main_rows':12,
        'current_new_conditions':7,'current_fresh_reference_fits':8})
    dump(OUT/'final_source_manifest.json',{p.name:sha(p) for p in (PROJECT/'baselines_v07').glob('*') if p.is_file()})
    print(table(summary,fields));print('ALL OUTPUTS COMPLETE; STOP')

if __name__=='__main__':main()
