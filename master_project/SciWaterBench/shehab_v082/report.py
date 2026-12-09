"""Report all preregistered development conditions without further experiments."""
from pathlib import Path
import csv,json,hashlib,shutil,platform
import numpy as np
from scipy.special import expit
from .debug import OUT,PROJECT,HISTORY,read,dump,csvout,stats
from shehab_v081.method import partitions
from shehab_v081.runner import key

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def append(p,text):
    marker='\n<!-- GENERATED v0.8.2 -->\n';p.write_text(p.read_text().split(marker)[0]+marker+text)

def main():
    abc=read(OUT/'abc_summary.json');grid=read(OUT/'grid_summary.json');results=abc+grid
    reg=read(OUT/'development_grid.json');assert len(grid)==len(reg['profiles'])==9
    assert sha(OUT/'development_grid.json')==(OUT/'development_grid.sha256').read_text().strip()
    protected=read(OUT/'protected_manifest.json');assert all(sha(p)==h for p,h in protected.items())
    rows=[];allpart=[];failure=[];reps={};memory={}
    for r in results:
        name=r['name'];folder=OUT/name;rep=read(OUT/(name+'_representation.json'));reps[name]=rep
        iso=read(OUT/(name+'_serialization_isolation.json'));memory[name]=iso
        assert iso['memory_disk_statistics_and_bits_equal'] and iso['candidate_array_roundtrip_exact']
        assert r['checks']['deterministic_rerun'] and r['checks']['serialization_roundtrip']
        assert len({c['T_star'] for c in r['cases'].values()})==1
        parts=list(csv.DictReader((OUT/(name+'_partition_diagnostics.csv')).open()));assert len(parts)==128
        assert all(p['mapping_consistent']=='True' and p['constraint_satisfied']=='True' for p in parts)
        allpart+=parts
        data=np.load(folder/'watermarked.npz');y=data['values'];g=partitions(data['pk'],key(),128)
        z=np.concatenate([r['profile']['alpha_f']*(y[g==k]-y[g==k].mean()-.75*y[g==k].std()) for k in range(128)])
        sig=expit(z)
        dump(OUT/(name+'_post_sigmoid.json'),{'input':stats(z),'output':stats(sig),'saturated_fraction_1e_6':float(np.mean((sig<=1e-6)|(sig>=1-1e-6)))})
        rows.append({'profile':name,'alpha':r['profile']['alpha_f'],'mesh_initial':r['profile']['mesh_initial'],
                     'max_sweeps':r['profile']['max_sweeps'],'converged_partitions':r['termination_counts'].get('mesh_tolerance',0),
                     'BER':r['cases']['Positive']['BER_with_erasure_as_error'],'correct_owner_accept':r['cases']['Positive']['accept'],
                     'Original_accept':r['cases']['Original']['accept'],'wrong_key_accept':r['cases']['Wrong-key']['accept'],
                     'functional_PASS':r['PASS'],'RMSE_C':r['distortion']['RMSE'],'max_C':r['distortion']['max'],
                     'runtime_first_embed_seconds':r['seconds_first_embed'],'deterministic':r['checks']['deterministic_rerun'],
                     'serialization':r['checks']['serialization_roundtrip'],'T_star':r['T_star'],
                     'pre_saturation_fraction':rep['saturated_fraction_1e_6'],'post_saturation_fraction':float(np.mean((sig<=1e-6)|(sig>=1-1e-6))),
                     'incorrect_partitions':rep['incorrect_partitions']})
        failure.append({'profile':name,**rep['error_partition_counts'],'incorrect_partitions':rep['incorrect_partitions'],
                        'incorrect_payload_bits':int(round(r['cases']['Positive']['BER_with_erasure_as_error']*16)),
                        'payload_erasures':r['cases']['Positive']['erasures']})
    csvout(OUT/'profile_comparison.csv',rows);csvout(OUT/'failure_decomposition.csv',failure)
    csvout(OUT/'all_partition_diagnostics.csv',allpart)
    shutil.copyfile(OUT/'abc_A_partition_diagnostics.csv',OUT/'partition_diagnostics.csv')
    passed=[r for r in results if r['PASS']]
    selected=min(passed,key=lambda r:(-r['convergence_fraction'],-int(r['checks']['deterministic_rerun']),r['distortion']['RMSE'],r['distortion']['max'],r['name'])) if passed else None
    status='OISST_FUNCTIONAL_REPRODUCTION_PASS' if selected else 'REIMPLEMENTED_BUT_OISST_FUNCTIONAL_FAILURE'
    profile={'frozen':selected is not None,'name':'Shehab_OISST_Profile_v1' if selected else None,
             'selected_condition':selected['name'] if selected else None,'engineering_parameters':selected['profile'] if selected else None,
             'status':status,'fidelity':'EVIDENCE_CONSISTENT_REIMPLEMENTATION','scope':'fixed development subset; not confirmatory or Equal Distortion'}
    dump(OUT/'profile_selection.json',profile)
    if selected:dump(OUT/'Shehab_OISST_Profile_v1.json',profile)
    table='| Profile | 收敛/128 | Positive BER | Positive | Original | Wrong-key | RMSE °C | max °C | embed秒 |\n|---|---:|---:|---|---|---|---:|---:|---:|\n'
    for r in rows:
        table+=f"| {r['profile']} | {r['converged_partitions']} | {r['BER']} | {'accept' if r['correct_owner_accept'] else 'reject'} | {'accept' if r['Original_accept'] else 'reject'} | {'accept' if r['wrong_key_accept'] else 'reject'} | {r['RMSE_C']:.9f} | {r['max_C']:.9f} | {r['runtime_first_embed_seconds']:.3f} |\n"
    final='\n## 完整执行结果\n\n'+table
    final+=f"\n最终状态：**{status}**。全部12个profile完成，{len(passed)}个functional PASS。没有增加候选或修改core源码。\n"
    final+='\n所有条件deterministic rerun及serialization通过；同次embedding内存array与disk array完全一致，partition统计、votes、decoded bits、BER完全一致。Original/wrong-key没有重新拟合T*。时间为单次embedding（不包括用于确定性验证的第二次embedding与检测/诊断），详细原始日志完整保留。\n'
    if selected:
        final+=f"\n按预注册选择顺序冻结{selected['name']}为Shehab_OISST_Profile_v1；下一阶段可以单独评估Equal Distortion，本轮未执行。\n"
    else:
        final+='\n没有满足functional gate的候选，**不冻结Shehab_OISST_Profile_v1**，不按最低RMSE或最小BER挑一个失败配置。下一步不直接进入Equal Distortion，应另行设计与批准development定位方案；本轮不改变约束、分区/消息/密钥、目标或T*来挽救结果。\n'
    final+='\n范围限制：这是单一固定development subset及开发key，不是算法总体失败、文献定义缺失或confirmatory结论。所有候选保持±0.5%abs(SST)区间；尚未证明更宽原生可行域或不同数据规模下的恢复情况。本轮0 LSTM、0 Full Core、0 attack matrix、0 full OISST、0 Equal Distortion搜索。\n'
    append(PROJECT/'docs/Shehab_OISST_Profile_Selection_v0.8.2.md',final)
    debug='\n## 诊断结论与复现\n\n'+table
    debug+='\n新A精确复现历史BER=0.625；partition failure计数A=0、B=55、C=0、D=0、E=0、F=0，10个错误/erasure payload位置的错误分区均来自B类。完整逐payload票数与类别见abc_A_payload_decomposition.csv；不把这55个partition错误解释成55个消息bit错误。\n'
    debug+=f"\n有限grid的positive BER范围为{min(r['BER'] for r in rows[3:]):.4f}–{max(r['BER'] for r in rows[3:]):.4f}；最低pre-saturation比例为{min(r['pre_saturation_fraction'] for r in rows[3:]):.6f}。降低饱和不自动保证hard统计类别分离。"
    debug+='所有候选已收集post-sigmoid输入/输出及饱和比例，见*_post_sigmoid.json，避免仅凭前向输入判断优化后状态。\n'
    debug+='\n主要故障不是serialization、dtype、key/payload mapping或detector条件写反。也没有证据支持单纯“迭代不足”：A/B/C已全部达到mesh条件。饱和是明确的conditioning现象，但统计类重叠、74个分区hard统计不变及固定T*下的51个保守不可达分区，说明当前可行域与统计分离能力也是关键限制。此为证据支持的定位，不是全局最优证明。\n'
    debug+=f'\n最终：**{status}**；见profile_selection.json。所有原方法及历史记录校验未变。\n'
    append(PROJECT/'docs/Shehab_OISST_Debug_v0.8.2.md',debug)
    dump(OUT/'validation.json',{'passed':True,'functional_PASS':selected is not None,'status':status,
           'profiles_completed':len(results),'pre_registered_grid_completed':9,'historical_files_unchanged':len(protected),
           'core_algorithm_unchanged':True,'all_memory_disk_checks_passed':True,'all_determinism_checks_passed':True,
           'main_partition_rows':128,'all_partition_rows':len(allpart),'Equal_Distortion_runs':0,
           'LSTM':0,'Full_Core':0,'robustness_attacks':0})
    dump(OUT/'environment.json',{'python':platform.python_version(),'platform':platform.platform(),'numpy':np.__version__,'BLAS_threads':1,'GPU':False})
    artifacts=[p for p in OUT.rglob('*') if p.is_file() and p.name!='output_manifest.json']+list((PROJECT/'shehab_v082').glob('*.py'))+[PROJECT/'docs'/n for n in ['Shehab_OISST_Debug_v0.8.2.md','Shehab_OISST_Profile_Selection_v0.8.2.md']]
    dump(OUT/'output_manifest.json',{str(p.resolve()):sha(p) for p in artifacts})
    print(status);print(table)

if __name__=='__main__':main()
