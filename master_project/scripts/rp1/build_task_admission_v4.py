"""Document-only admission review: read saved results, bind artifacts, never run models."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import html
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/rp1/task_admission_review_v4_3.json'


def build(out, cfg, datasets, workbook, sources):
    checks = []
    def bind(path, expected=None):
        p = ROOT / path
        key = str(p.relative_to(ROOT))
        if key not in sources:
            h = hashlib.sha256()
            with p.open('rb') as f:
                for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''): h.update(chunk)
            sources[key] = h.hexdigest()
        if expected:
            assert sources[key] == expected, ('source hash mismatch', key)
            checks.append({'file':key, 'expected_sha256':expected, 'result':'matched'})
        return key
    def read(path):
        return json.loads((ROOT / bind(path)).read_text())
    review = read(CONFIG)
    review['datasets']={k:v for k,v in review['datasets'].items() if k in datasets}
    active_ids={t['task_id'] for t in cfg['tasks']}
    review['tasks']={k:v for k,v in review['tasks'].items() if k in active_ids}
    review['version']='v4.4'
    review['selection']=cfg['selection']
    bind(Path(__file__))
    helper='scripts/rp1/inspect_saved_task_outputs_v4.py'
    bind(helper)
    saved=json.loads(subprocess.run([str(ROOT/'.venv/bin/python'),str(ROOT/helper)],check=True,capture_output=True,text=True).stdout)
    for p, sha in saved['files'].items(): bind(p,sha)
    (out/'saved_output_binding.json').write_text(json.dumps(saved,ensure_ascii=False,indent=2)+'\n')
    quality_verification = read('results/rp1_task_quality_audit_v1/verification.json')
    assert quality_verification['passed']
    bind('results/rp1_task_quality_audit_v1/details.json', quality_verification['details_sha256'])
    training = read('results/rp1_training_use_v1/baseline_check.json')
    training_protocol = read('configs/rp1/training_use_v1/protocol.json')
    baseline_rows, config_rows, conclusion_rows, main, history = [], [], [], [], []
    raw_baselines, data_bindings = {}, {}
    units = {'D03':'人次','D07':'prepared速度单位','D08':'评分','D09':'kW','D10':'μg/m³','D13':'MPa','D16':'Wh','D17':'K','D18':'K','D19':'mm/day'}
    def fmt(v): return f'{v:.6f}'
    def simple(b):
        names={'training_mean':'训练均值','training_majority':'训练多数类','constant_prior':'训练先验','training_prior':'训练先验','persistence':'持久性'}
        parts=[]
        for k,v in b['simple_references'].items():
            metric = 'rmse' if 'rmse' in v else 'macro_f1'
            parts.append(f'{names.get(k,k)} {"RMSE" if metric=="rmse" else "宏F1"}={fmt(v[metric])}')
        return '；'.join(parts)
    for did, d in review['datasets'].items():
        meta=read(d['metadata']); bind(d['program_source'])
        b = read(f'results/rp1_task_quality_audit_v1/baselines/{did}.json') if did!='D25' else None
        bind(d['prepared'], b.get('prepared_sha256') if b else None)
        model = str(Path(d['metadata']).parent/'model.npz')
        artifacts = [d['metadata'], d['prepared'],d['program_source']]
        if (ROOT/model).exists():
            bind(model,b.get('model_sha256') if b else None); artifacts.append(model)
        if b: raw_baselines[did]=b
        data_bindings[did]=artifacts
    for t in cfg['tasks']:
        tid,did=t['task_id'],t['dataset_id'];r=review['tasks'][tid];d=review['datasets'][did]
        ds=datasets[did];b=raw_baselines.get(did); artifacts=list(data_bindings[did])
        program=t['program'];scope=t['scoring_scope'];target=d['target'];score_digest='不适用：原始程序输出参照；有效域规则见评分范围。'
        perf=t['view'].endswith('任务性能变化') and '-T' in tid
        original='不设预测性能：参照为固定程序作用于原始输入的输出。'
        reference='不适用：确定性输出保持不使用多数类或均值预测器。'
        quality='已核对程序定义、输入结构和单位；尚未绑定本版评分范围的独立原始输出产物及有效位置清单。'
        state='待补：输出基线绑定';gap='登记本版评分范围的原始输出文件、输出摘要和有效位置；先查找历史产物，不能将原始对自身误差为0写成质量通过。'
        level='L0：定义已登记，暂不进入合格用途比较'
        if perf:
            bp=f'results/rp1_task_quality_audit_v1/baselines/{did}.json';artifacts.append(bp)
            metric=b['primary_metric'];value=b['original_primary'];raw=b['raw_metrics']
            original=f'{"RMSE" if metric=="rmse" else "宏F1"}={fmt(value)}'+(' '+units[did] if did in units else '')
            reference=simple(b)
            n=b['split_check']['scored_validation_records']
            scope+=f'；完整验证评分记录数={n}（不以水印修改子集代替完整评分范围）'
            score_digest='评分索引数组SHA256='+b['score_indices_sha256']+'；原始预测数组SHA256='+b['original_prediction_sha256']+'；数组摘要含shape、dtype与连续字节，不是NPZ文件摘要。'
            overlap={k:v for k,v in b['split_check'].items() if 'overlap' in k}
            assert all(v==0 for v in overlap.values())
            quality='已有保存结果算术核查通过；训练与验证记录交集为0'
            if len(overlap)>1: quality+='，分组／患者／受试者交集检查='+json.dumps(overlap,ensure_ascii=False)
            if 'zero_recall_present_classes' in raw:
                quality+='；零召回类别='+str(raw['zero_recall_present_classes'])+'；最小类别支持数='+str(raw['min_present_class_count'])
            else: quality+='；已记录原始性能和训练侧简单参照'
            state='通过：性能变化比较';gap='准入证据已齐。若要判断满足实际用途，另需有来源的用途门槛及水印后结果。';level='L1：固定任务性能变化'
            if did=='D03':
                state='待补：持久性参照';gap=r['specific_note'];level='L0：可列已有性能变化，未通过预测任务准入'
            if did in ('D12','D22'):
                p=f'results/rp1_task_model_validation_v1/baselines/{did}/record.json';rec=read(p);artifacts.append(p)
                m=f'results/rp1_task_model_validation_v1/models/{did}/extra_trees_balanced/model.joblib'
                pred=f'results/rp1_task_model_validation_v1/baselines/{did}/prediction.npz'
                bind(m,rec['model_sha256']);bind(pred,rec['prediction_sha256']);artifacts += [m,pred]
                selection='results/rp1_task_model_validation_v1/selection.json';bind(selection,rec['selection_sha256']);artifacts.append(selection)
                value=rec['new']['macro_f1'];original='宏F1='+fmt(value)+'（开发集选择后的ExtraTrees）'
                program='ExtraTrees：256棵树，max_features=sqrt，min_samples_leaf=1，class_weight=balanced，n_jobs=4，seed=20261023；开发集选择后冻结'
                protocol='configs/rp1/task_model_validation_v1/protocol.json';read(protocol);artifacts.append(protocol)
                mr=f'results/rp1_task_model_validation_v1/models/{did}/extra_trees_balanced/record.json';read(mr);artifacts.append(mr)
                score_digest='评分索引沿用原始数据版本：'+b['score_indices_sha256']+'；选定模型预测文件SHA256='+rec['prediction_sha256']
                quality+='；选定模型零召回类别='+str(rec['new']['zero_recall_classes'])+'；各类支持数='+str(rec['new']['support'])
                # Remove stale old-model defect text from the current model review.
                quality='训练/验证原始索引隔离检查通过；模型仅用开发集选择；新模型零召回类别='+str(rec['new']['zero_recall_classes'])+'；各类支持数='+str(rec['new']['support'])
                if did=='D22':state='暂停：零召回类别';gap=r['specific_note'];level='L0：仅记录缺陷，不能用性能不变说明用途保持'
            elif did=='D20':
                p='results/rp1_scientific_expansion_v3/baselines/D20/validation/record.json';rec=read(p);artifacts.append(p)
                assert rec['clean_task']['macro_f1']==value
                recalls={}
                for label,v in rec['clean_task']['per_class'].items():
                    tp=v['f1']*(v['positives']+v['predicted_positives'])/2
                    assert abs(tp-round(tp))<1e-8
                    recalls[label]=round(tp)/v['positives']
                assert min(recalls.values())>0
                quality+='；五标签均非常量输出；由已存F1及计数回读召回：'+ '、'.join(f'{k}={fmt(v)}' for k,v in recalls.items())
                program+='；阈值固定为[0.50,0.35,0.35,0.30,0.30]，均在开发折选择'
            if did not in ('D12','D22'):
                if did=='D24': pred=str(Path(d['metadata']).parent/'validation_prediction.npz')
                else:
                    pred=next(str(p.relative_to(ROOT)) for group in ('rp1_legacy_uniform_v4','rp1_domain_expansion_v5','rp1_numerical_methods_v2','rp1_scientific_expansion_v3') if (p:=ROOT/f'results/{group}/baselines/{did}/validation/controls.npz').exists())
                bind(pred);artifacts.append(pred)
            if metric=='rmse':
                assert value < b['simple_references']['training_mean']['rmse']
                if 'persistence' in b['simple_references']:assert value < b['simple_references']['persistence']['rmse']
            elif did!='D22':assert value>max(v['macro_f1'] for v in b['simple_references'].values())
        elif tid in ('D04-T01','D04-T02'):
            original='原始932个单元年、340180个评分日；事件成员日85502。' if tid.endswith('T01') else '原始DHW数组作为参照；原始对自身RMSE=0仅为恒等关系。'
            target='固定气候参考下，原始SST计算的MHW成员布尔序列' if tid.endswith('T01') else '固定MMM参考下，原始SST计算的DHW序列（℃·周）'
            quality='已有原始事件输出核查；365日评分范围、历史气候参考与目标通道已保存；无独立事件真值标签。'
            state='通过：输出变化比较';level='L1：固定程序输出变化';gap='准入证据已齐；实际预警用途要求尚无容差依据。'
            p='results/rp1_task_quality_audit_v1/baselines/D04.json';artifacts.append(p)
            pred='results/rp1_legacy_uniform_v4/baselines/D04/validation/controls.npz';bind(pred);artifacts.append(pred)
            scope+='；932×365=340180个评分日；窗口前90日只作计算上下文'
        elif did=='D25':
            p='results/rp1_dem_benchmark_v1/baselines/validation/record.json';rec=read(p);artifacts.append(p)
            pred='results/rp1_dem_benchmark_v1/baselines/validation/terrain.npz';bind(pred,rec['terrain_sha256']);artifacts.append(pred)
            bind('configs/rp1/dem_benchmark_v1/protocol.json');artifacts.append('configs/rp1/dem_benchmark_v1/protocol.json')
            original='内部3844点；坡度[最小、中位、95%分位、最大]='+str(rec['slope_degrees_quantiles'])+'度' if tid.endswith('T01') else '原始坡向有效3839点，平坦无定义5点；角度按圆周差计分'
            quality='已有地形输出与SHA256；原始表示误差0m；验证区域高程缺失0；边界不评分、平坦点排除规则已明确。'
            target='原始高程经固定WGS84局地差分所得'+('坡度（度）' if tid.endswith('T01') else '坡向（度）')
            state='通过：输出变化比较';level='L1：固定程序输出变化';gap='准入证据已齐；1m工程扰动预算不能充当实际用途容差。'
        elif '-S' in tid:
            if did in ('D19','D23','D24'):
                rows=[x for x in training['rows'] if x['dataset']==did];assert rows
                metric='rmse' if did=='D19' else 'macro_f1';mlabel='RMSE' if did=='D19' else '宏F1'
                original='；'.join(f"历史模型种子{x['model_seed']}：{mlabel}={fmt(x['raw']['test'][metric])}" for x in rows)
                reference=('持久性' if did=='D19' else '训练多数类')+' '+mlabel+'='+fmt(rows[0]['reference']['test'][metric])
                quality='历史开发集均优于简单参照；验证结果逐模型保留，不汇总均值，不择优选种子。'
                state='历史补充：原始基线通过';level='L1：历史训练用途变化，批次单列'
                gap='历史多种子/多水印批次不改写；后续按单条件一次规则另行登记，不能与固定模型推理结果混合。'
                program='标准化Ridge alpha=10，非负截断' if did=='D19' else 'ExtraTreesClassifier：96棵树，max_depth=24，min_samples_leaf=2，max_features=sqrt，class_weight=balanced，n_jobs=1'
                scope=f"完整原始干净测试集{rows[0]['raw']['test']['n']}条；训练只修改split=0；开发和验证输入保持原始；按历史模型种子分别比较"
                artifacts+=['results/rp1_training_use_v1/baseline_check.json','configs/rp1/training_use_v1/protocol.json']
                for x in rows:
                    p=f"results/rp1_training_use_v1/controls/{did}/s{x['model_seed']}/raw/record.json";rec=read(p);artifacts.append(p)
                    for ap,sha in rec['artifacts'].items():bind(ap,sha);artifacts.append(ap)
                    history.append({'任务编号':tid,'历史模型种子':str(x['model_seed']),'模型或程序':program,'原始性能':mlabel+'='+repr(rec['test'][metric]),'简单参照':mlabel+'='+repr(x['reference']['test'][metric]),'开发集优于参照':str(x['development_better_than_simple']),'结果记录':p})
            elif did=='D21':
                p='results/rp1_zero_cluster_v1/cluster_model/record.json';rec=read(p);artifacts.append(p)
                val=next(x for x in rec['baselines'] if x['phase']=='validation')
                original='验证集外部ARI='+fmt(val['ari'])+'；120条、5簇，簇计数='+str(val['cluster_counts'])
                reference='开发集置换ARI的95%分位='+fmt(rec['quality']['permutation_ari_q95'])+'；开发集原始ARI=1；置换参照与验证分数分开解释'
                quality='开发集外部质量高于置换参照；非退化5簇；冻结训练侧模型与中心；历史初始化不在本轮重做。'
                state='通过：补充用途比较';level='L1：外部聚类质量变化及输出一致性';gap='应用用途容差未提供；标签符合程度不等于临床分型有效。'
                program='固定5簇K-means；保存模型与中心；历史选定seed=0'
                scope='原始验证集120条、训练侧固定512字段；U12a对真实类别，U12b对同一原始模型输出'
                target='真实癌症类别与原始聚类归属分别作为U12a、U12b参照'
                for fn,key in [('model.npz','model_sha256'),('baseline.npz','baseline_sha256')]:
                    ap='results/rp1_zero_cluster_v1/cluster_model/'+fn;bind(ap,rec[key]);artifacts.append(ap)
            else:
                p='results/rp1_parameter_anomaly_v1/anomaly_model/record.json';rec=read(p);artifacts.append(p)
                val=next(x for x in rec['baselines'] if x['phase']=='validation')
                original='验证集AP=1.000000；FPR=0/54=0；召回115/115=1'
                reference='验证集无技能AP（异常占比）='+fmt(val['no_skill_ap'])+'；FPR无对应随机AP参照'
                quality='仅437个训练正常周期建模；阈值用55个开发正常周期冻结；验证未参与训练或阈值选择。校准集FPR=5/31，不能把验证FPR=0外推到所有数据。'
                state='通过：补充用途比较';level='L1：异常检测性能变化';gap='用途要求未登记；AP与固定阈值FPR分别报告。'
                program='240维周期特征；k=20近邻异常评分；阈值score>'+repr(rec['threshold'])
                scope='验证169周期：正常54、异常115；AP对全部周期，FPR只对54个正常周期'
                target='原始冷却器正常／异常标签；模型、正常训练集和阈值固定'
                for fn,key in [('model.npz','model_sha256'),('baseline_scores.npz','baseline_scores_sha256')]:
                    ap='results/rp1_parameter_anomaly_v1/anomaly_model/'+fn;bind(ap,rec[key]);artifacts.append(ap)
        else:
            target='原始输入经本行固定程序计算的'+t['task'].replace('计算','').replace('提取','')
        if tid in ('D09-T02','D13-T02','D10-T02','D10-T03'):
            s=saved['datasets'][did];protocol=read(s['protocol']);verification=read(s['verification'])
            assert verification['status']=='passed'
            for p in (d['metadata'],d['prepared']):bind(p,protocol['sources'][p])
            artifacts += [s['artifact'],s['protocol'],s['verification'],helper]
            original=f"已存原始输出{s['original_output_count']}个；最小/均值/最大={fmt(s['original_output_min'])}/{fmt(s['original_output_mean'])}/{fmt(s['original_output_max'])}"
            if tid=='D10-T03':original='完整站点日492个；原始唯一峰459日、并列峰33日；raw__earliest与raw__unique已绑定'
            quality=f"已有独立公式核查通过；本轮核对{s['copies_equal']}份历史产物的原始输出及索引一致，全部索引与split=3及row_ids匹配。"
            state='通过：输出变化比较';level='L1：固定程序输出变化';gap='准入证据已齐；用途容差尚无来源。'
            score_digest='保存原始输出数组与索引SHA256='+json.dumps(s['arrays_sha256'],ensure_ascii=False)+'；不是NPZ文件摘要。'
            if did=='D09':scope='完整7623条split=3数值记录，raw_scalar[:,0]，Wh；不同于预测任务的6968个目标行，不作小时总电量解释'
            elif did=='D13':scope='完整163条split=3配比记录，raw_scalar[:,1]为水胶比，原始输出均有限；候选分母非正的记录单列'
            else:scope='完整16797条split=3数值记录组成492个完整站点日；groups与day_names绑定；'+('raw__mean[:,0]为PM2.5日均值，μg/m³' if tid=='D10-T02' else 'raw__earliest[:,0]与raw__unique[:,0]，原始唯一峰459日；原始并列33日及候选新增并列日单列，记录共同有效分母')
        if r['role']=='结构诊断':
            state='诊断单列：不计用途准入';level='D：结构变化解释';gap='作为诊断保留；原始输出及有效域仍需绑定。不能用诊断结果替代实际用途结论。'
            quality+='；本轮核定为结构诊断。'
            t['view']='结构诊断／派生量变化（不计实际用途覆盖）'
        if tid=='D07-T03':
            program='evaluation_revision_v1.py:pde_quantities；中心差分分母16，采用源网格索引距离'
            scope='验证4轨迹×8帧×62×62内部点；单位为速度/源网格索引；不混用分母2的历史版本'
        if tid=='D14-T02':scope='原始验证受试者的完整128点窗口；全部窗口×128点一次汇总RMSE（g）；不以逐窗口RMSE均值代替'
        if tid=='D10-T03':scope+='；原始存在并列峰的日单列；候选产生并列峰也单列，记录有效日数和排除日数'
        if tid=='D22-T02':scope='16传感器各取feature1（原始响应）和feature2（归一化响应），各算一组Spearman；不混成128维排序'
        if '-T' in tid and not perf and did not in ('D04','D25'):
            scope+='；冻结split=3原始有效输入，禁止仅按算法实际修改位置评分'
        if d['lags_hours'] is not None and perf:scope+='；模型输入滞后小时='+str(d['lags_hours'])+'；任务目标行及输入行由prepared中的task_target_indices/task_input_indices绑定'
        if '-S' in tid:
            score_digest='评分索引、标签及原始输出由本行所绑定的模型记录与预测/基线NPZ引用；文件SHA256见版本列。历史训练任务按每个原始模型记录独立绑定，不混用固定推理任务预测。'
        elif did=='D04':
            score_digest='原始评分索引数组SHA256='+b['score_indices_sha256']+'；原始预测数组SHA256='+b['original_prediction_sha256']+'；数组摘要不是NPZ文件摘要。'
        artifacts += [e.split('#')[0] for e in t['evidence']]
        artifacts=list(dict.fromkeys(artifacts))
        for p in artifacts:bind(p)
        note=r['specific_note']
        original_details={'任务编号':tid,'原始性能或输出基线':original,'简单参照':reference,'已做质量检查':quality,'准入结论':state,'尚缺证据或结论边界':gap+' '+note,'核查来源':'；'.join(artifacts)}
        baseline_rows.append(original_details)
        fieldlist=d['input_fields'];fieldtext='、'.join(fieldlist) if len(fieldlist)<=26 else f"{len(fieldlist)}个固定字段；完整有序字段清单见task_admission_review_v4_3.json#/datasets/{did}/input_fields"
        versions='；'.join(p+'#sha256='+sources[p] for p in artifacts)
        config_rows.append({'任务编号':tid,'输入单元':ds['记录单位与字段'],'可修改字段':fieldtext,'受保护字段':ds['受保护字段'],'目标或原始输出参照':target,'数据划分':ds['数据划分摘要'],'模型或程序':program,'水印作用位置':t['watermark_stage'],'评分范围与单位':scope,'索引及预测绑定':score_digest,'输入索引数组':json.dumps(d['index_arrays'],ensure_ascii=False),'版本与文件引用':versions})
        conclusion_rows.append({'任务编号':tid,'任务定位':r['role'],'准入结论':state,'结论层级':level,'允许表述':'按本行固定参照报告变化与有效评分范围。' if level.startswith('L1') else ('仅报告结构诊断，不能代表领域用途。' if level.startswith('D：') else '保留既有数值；补齐准入证据前不列入合格用途比较。'),'满足用途要求的依据':'未提供有来源、适用范围明确的用途门槛；本轮无此级别结论。','下一步':gap})
        main.append({'任务编号':tid,'任务与定位':t['task']+'\n'+r['role'],'具体用途与覆盖作用':r['purpose']+'。'+r['coverage'],'原始基线':original,'简单参照':reference,'准入结论':state,'结论层级':level})
        t['program']=program;t['scoring_scope']=scope
        t['decision']=state;t['note']=r['role']+'；'+r['coverage']+' '+note
        t['admission']={**r,**original_details,'target':target,'level':level,'gap':gap,'versions':versions,'score_binding':score_digest,'input_fields':fieldtext}
    cfg['version']='v4.4';cfg['scope']='任务准入审查与指标对应；本轮未运行实验'
    for rule in cfg['rules']:
        if rule['编号']=='Q04':
            rule['规则内容']+=' 本轮保留12项核心、19项补充、8项结构诊断；角色与准入结论分开登记。核心任务逐项说明独特覆盖，诊断不计作实际用途覆盖。'
        elif rule['编号']=='Q06':
            rule['规则内容']+=' 本轮已回读保存基线并核对版本；分类采用非零逐类召回和优于简单参照的最低核查条件，多标签另核对逐标签计数及阈值。这是追溯核查，不能表述为实验前预注册或领域合格标准。'
        elif rule['编号']=='Q12':
            rule['规则内容']='本轮清单保留20个数据集、28项通过准入的用途任务；8项诊断和3项历史训练任务单列，共39项。D03和D22数据集已移出，D19仅移除未准入的累计任务。移除依据另表保留，原始数据和历史结果不变。实际用途门槛均未提供，暂不输出用途达标结论。后续实验仍按同条件一次执行；本轮不运行实验。'
    for audit in cfg['audit']:
        if audit['数据集']=='D19':
            audit['处理决定']='移出当前清单；保留历史归并依据'
            audit['依据与结果解释']+=' v4.4中累计任务亦已移除，当前D19保留下一日流量预测。'
        elif audit['数据集']=='D22':
            audit['处理决定']='历史审查记录；数据集已移出'
        elif audit['数据集']=='D21／D22':
            audit['依据与结果解释']+=' 当前只保留D21诊断；D22随数据集移除。'
        if audit['对应位置']=='D07-T02／U07':
            audit['处理决定']='保留为结构诊断'
            audit['依据与结果解释']+=' 本轮只用于解释向量幅值变化，不计作独立实际用途。'
        elif audit['对应位置']=='D07-T03／U07':
            audit['处理决定']='结构诊断；冻结/16版本'
            audit['依据与结果解释']+=' 当前采用evaluation_revision_v1.py的/16版本；不解释为物理方程求解精度。'
    tables=[('任务准入总表',main),('原始基线核查',baseline_rows),('任务配置与版本',config_rows),('任务结论层级',conclusion_rows),('历史训练基线',history)]
    from render_task_admission_lists_v4 import make_tables, render as render_lists
    bind('scripts/rp1/render_task_admission_lists_v4.py')
    lists=make_tables(cfg['tasks'],datasets,cfg['removed_tasks'])
    for name,rows in lists+tables:
        assert all(all(v is not None and str(v)!='' for v in row.values()) for row in rows)
        with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    workbook(lists+tables,filename='任务准入审查.xlsx',verification='admission_workbook_verification.json')
    counts={'roles':dict(Counter(r['任务定位'] for r in conclusion_rows)), 'admission':dict(Counter(r['准入结论'] for r in conclusion_rows)),'core_admission':dict(Counter(r['准入结论'] for r in conclusion_rows if r['任务定位']=='核心任务'))}
    summary={'version':'v4.4','tasks':len(main),'counts':counts,'domain_utility_qualified':0,'source_checks':checks,'scope':'读取已有基线与程序；校验文件SHA256；PTB-XL召回由已存计数和F1换算；未重新计算预测或运行水印实验','experiment_runs':0,'model_fits':0,'model_inference_runs':0}
    (out/'task_admission_verification.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    (out/'任务准入登记.json').write_text(json.dumps(review,ensure_ascii=False,indent=2)+'\n')
    render(out,tables,review['selection_basis'],counts)
    (out/'任务准入审查.html').replace(out/'任务准入审查_详细证据.html')
    render_lists(out,lists,cfg['tasks'])
    return counts


def render(out,tables,basis,counts):
    data=json.dumps(dict(tables),ensure_ascii=False).replace('<','\\u003c')
    text='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>任务准入审查 v4.4</title><style>
@font-face{font-family:LocalCN;src:url(ui_font.ttf)}*{box-sizing:border-box}body{margin:0;background:#f4f6f8;color:#213746;font:15px/1.75 LocalCN,"Microsoft YaHei",sans-serif}header{background:#203d50;color:white;padding:22px 28px}h1{margin:0;font-size:27px}header a{color:#d3edff}main{padding:20px 24px}a{color:#206284}.note{padding:14px 18px;background:#e6eef3;margin:12px 0}nav,.bar{display:flex;gap:10px;flex-wrap:wrap;margin:15px 0}button,input,select{font:inherit;padding:7px 10px;border:1px solid #b7c9d4;border-radius:4px;background:white;color:#213746}button{cursor:pointer}button.active{background:#203d50;color:white}.scroll{overflow:auto;max-height:72vh;background:white;border:1px solid #cbd7de}table{width:100%;min-width:1250px;table-layout:fixed;border-spacing:0}th,td{padding:11px 12px;border-bottom:1px solid #dce5e9;text-align:left;vertical-align:top;white-space:pre-line;overflow-wrap:anywhere}th{position:sticky;top:0;background:#e2edf3;z-index:1}td{font-size:14px}tr:nth-child(even){background:#f7fafb}summary{cursor:pointer;color:#206284}details{margin-top:10px}dt{font-weight:bold;margin-top:8px}dd{margin:0}li{margin:5px 0}</style>
<header><h1>任务准入审查</h1><p>v4.4 · 39项登记 · 12项核心、19项补充、8项诊断 · 只整理已有证据</p><a href="任务准入审查.xlsx">下载Excel</a> · <a href="数据集与任务表.html">数据集与任务表</a> · <a href="评价指标体系表_BER统一版.html">评价指标体系表</a></header>
<main><div class="note"><b>首轮结论：</b>28项通过变化比较准入；8项诊断单列；3项历史训练任务单列。12项核心任务全部通过。未准入的D03、D22及D19累计任务已移出当前清单，移除依据另表保留。<br>当前没有任务具备“满足实际用途要求”的完整判据。基线合格、变化较小、输出未变与用途达标分开判断。</div>
<details><summary>本轮任务选择与准入规则</summary><p>BASIS</p><ol><li>分类检查简单参照、逐类非零召回和数据划分；多标签检查逐标签计数、召回与冻结阈值。回归对照训练均值；预测还须对照持久性；重建对照均值场。</li><li>确定性任务以原始输入的固定程序输出为参照。只有原始输出产物、有效域和单位已绑定，才通过输出比较准入；自比较误差为0不证明领域准确性。</li><li>上述是本轮追溯核查规则，不能写成实验前注册。通过不表示最优模型或领域达标。历史多数类、均值、RMSE等是质量参照，不增加水印指标数量。</li><li>变化比较使用完整验证评分范围，修改子集可另列；不同任务不汇总成一个用途得分。历史多种子原样保留，后续实验遵守同条件一次。</li><li>实际用途达标需要明确用途、适用数据范围、来源与数值齐全的门槛，并分别核对原始及水印后结果。工程扰动预算、任意1%/5%性能降幅不自动成为用途容差。</li></ol></details>
<nav id="tabs"></nav><div class="bar"><input id="search" placeholder="搜索任务、状态或基线" aria-label="搜索"><select id="role" aria-label="任务定位"><option value="">全部定位</option><option>核心任务</option><option>补充任务</option><option>结构诊断</option></select><span id="count"></span><a id="csv">下载CSV</a></div><div class="scroll"><table><colgroup id="cols"></colgroup><thead id="head"></thead><tbody id="body"></tbody></table></div><p>配置页展示主要字段，展开“字段与版本”查看完整绑定；所有文件SHA256与数组SHA256明确区分。来源核查范围见 <a href="task_admission_verification.json">核查记录</a>。</p></main>
<script>const tables=PAYLOAD,$=id=>document.getElementById(id);const roles=Object.fromEntries(tables['任务结论层级'].map(r=>[r['任务编号'],r['任务定位']]));let current='任务准入总表';const node=(tag,text)=>{const e=document.createElement(tag);e.textContent=text;return e};function render(){let all=tables[current],allkeys=Object.keys(all[0]);let keys=allkeys.filter(k=>!['核查来源','版本与文件引用','输入索引数组','索引及预测绑定','受保护字段','可修改字段'].includes(k));$('head').replaceChildren();$('cols').replaceChildren();let hr=node('tr','');keys.forEach(k=>{hr.append(node('th',k));let c=document.createElement('col');c.style.width=k==='任务编号'?'90px':(k==='准入结论'?'180px':'250px');$('cols').append(c)});$('head').append(hr);$('body').replaceChildren();const q=$('search').value.toLowerCase(),role=$('role').value;let rows=all.filter(r=>(/^d\\d{2}(?:-[ts]\\d{2})?$/.test(q)?r['任务编号'].toLowerCase().startsWith(q):Object.values(r).join(' ').toLowerCase().includes(q))&&(!role||roles[r['任务编号']]===role));for(const r of rows){let tr=node('tr','');keys.forEach((k,i)=>{let td=node('td',r[k]);if(i===0&&keys.length<allkeys.length){let d=node('details','');d.append(node('summary','字段与版本'));let dl=node('dl','');for(const key of allkeys.filter(k=>!keys.includes(k))){dl.append(node('dt',key),node('dd',r[key]))}d.append(dl);td.append(d)}tr.append(td)});$('body').append(tr)}$('count').textContent=rows.length+' / '+all.length+' 条';$('csv').href=current+'.csv';for(const b of $('tabs').children)b.classList.toggle('active',b.textContent===current)}for(const name of Object.keys(tables)){let b=node('button',name);b.onclick=()=>{current=name;render()};$('tabs').append(b)}$('search').oninput=render;$('role').onchange=render;render();</script></html>'''
    passed=sum(v for k,v in counts['admission'].items() if k.startswith('通过：'))
    pending=sum(v for k,v in counts['admission'].items() if k.startswith('待补：'))
    text=text.replace('24项通过变化比较准入；6项待补证据',f'{passed}项通过变化比较准入；{pending}项待补证据')
    (out/'任务准入审查.html').write_text(text.replace('PAYLOAD',data).replace('BASIS',html.escape(basis)),encoding='utf-8')
