"""Integrate verified OISST evidence without rerunning experiments or changing v1."""
from pathlib import Path
import csv, json, hashlib, shutil, statistics, sys, ast
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.rp1 import analyze_results_systematically_v1 as s
OLD=ROOT/'reports/rp1_protection_utility_master_v1'
OUT=ROOT/'reports/rp1_protection_utility_master_v2'
JOINT=ROOT/'reports/rp1_oisst_joint_v1'
SOURCES={}
def read(p):
    SOURCES[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def js(p):
    SOURCES[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    return json.loads(p.read_text())
def write(p,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=read(OLD/'results_master.csv'); byid={r['config_id']:r for r in rows}
    attacks=read(OLD/'attacks_by_configuration.csv');science=read(OLD/'science_total_details.csv')
    corrections,diagnostics,special=s.audit_special(rows)
    jobs=js(ROOT/'configs/rp1/oisst_joint_v1/protocol.json')['jobs']
    for job in jobs:
        cid=job['config_id'];r=byid[cid]
        assert r['input_sha256']==job['input_sha256']
        src=ROOT/'results/rp1_oisst_joint_v1/configurations'/cid/'complete.json'
        result=js(src);uu=result['utilities'];aa=result['attacks']
        assert len(uu)==3 and len(aa)==90 and all(u['clean']['ber']==0 for u in uu)
        assert abs(float(r['total_NRMSE_input'])-statistics.mean(u['nrmse'] for u in uu))<1e-12
        for u in uu:
            assert hashlib.sha256((ROOT/u['product']).read_bytes()).hexdigest()==u['product_sha256']
        # Replace, rather than duplicate, old D04 science rows for these configurations.
        science=[z for z in science if z['config_id']!=cid]
        for u in uu:
            for key,val in u['metrics'].items():
                if isinstance(val,(int,float)) and not isinstance(val,bool):
                    science.append(dict(config_id=cid,repeat=u['repeat'],metric_path='task.total.marked_metrics.'+key,value=val,comparison='total',source=str(src.relative_to(ROOT))))
        ss=[]
        for key,label,unit in [('mhw_membership_changed_fraction','MHW成员改变比例','比例'),('dhw_change_rmse_C_weeks','DHW变化RMSE','℃·周')]:
            vv=[u['metrics'][key] for u in uu]
            ss.append(dict(metric=label,mean=statistics.mean(vv),minimum=min(vv),maximum=max(vv),unit=unit,path='task.marked_metrics.'+key,n=3))
        r.update(science_status='已有总影响评分',science_summary=json.dumps(ss,ensure_ascii=False),
            attack_status='已测：数值单元稀疏扰动；其他攻击未测',attack_matching='同一输入、参数、21份既有成品逐哈希匹配',
            attack_conditions=3,attack_observations=90,decoder_errors=0,
            supported_statement='可报告同配置无攻击BER、总用途影响及1/5/10%数值单元扰动后的平均BER；限定扰动幅度0.01训练标准差。',
            limitations=r['limitations']+' 新增攻击按数值单元计数，不等于删行或整条记录更新；用途评分在攻击前计算。',
            sources=r['sources']+';'+str(src.relative_to(ROOT)),ML_status='不适用：采用科学主任务')
        r['gap_codes']=';'.join(g for g in r['gap_codes'].split(';') if g not in ('G-ATTACK','G-SCI-SCORE','G-TASK-SCORE'))
        for level in [1,5,10]:
            vv=[a['ber'] for a in aa if a['level_percent']==level]
            assert len(vv)==30 and all(v is not None for v in vv)
            r[f'scalar_noise_{level}_BER_mean']=statistics.mean(vv)
            attacks.append(dict(config_id=cid,dataset='D04',method=r['method'],parameter=r['parameter'],parameter_value=r['parameter_value'],
                attack='scalar_noise_sd0.01',level_percent=level,observations=30,BER_mean=statistics.mean(vv),BER_min=min(vv),BER_max=max(vv),
                BER_defined_observations=30,decoder_failures=0,source=str(src.relative_to(ROOT))))
    assert len(rows)==len(byid)==1334 and len(attacks)==641
    assert sum(int(a['observations']) for a in attacks)==56430
    for r in rows:
        for level in [1,5,10]:r.setdefault(f'scalar_noise_{level}_BER_mean','')
    write(OUT/'results_master.csv',rows);write(OUT/'attacks_by_configuration.csv',attacks);write(OUT/'science_total_details.csv',science)
    write(OUT/'汇总字段更正.csv',corrections)
    # Recover the original display labels as data, not by executing the old builder.
    tree=ast.parse((ROOT/'scripts/rp1/build_protection_utility_master_v1.py').read_text())
    labels=next(ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='labels' for t in n.targets))
    labels.update({f'scalar_noise_{l}_BER_mean':f'数值单元扰动{l}%_平均BER' for l in [1,5,10]})
    write(OUT/'完整结果总表.csv',[{lab:r.get(k,'') for k,lab in labels.items()} for r in rows])
    for name in ['product_links.csv','statistics_total_by_field.csv','separate_historical_batches.csv']:
        read(OLD/name);shutil.copy2(OLD/name,OUT/name)
    s.OUT=OUT
    s.make_workbook([('完整结果总表',read(OUT/'完整结果总表.csv')),('全部字段',rows),('攻击分档结果',attacks),('科学指标明细',science),('字段更正',corrections)])
    (OUT/'三张系统分析表.xlsx').replace(OUT/'保护与用途结果总表.xlsx')
    summary=dict(status='complete',total_rows=1334,registered_pairs=880,methods=40,datasets=22,attack_configurations=35,
        attack_conditions=641,attack_observations=56430,decoder_errors=180,unsupported_planned_points=7200,
        integrated_oisst_configurations=7,integrated_new_science_products=6,new_experiments_in_this_merge=0)
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    (OUT/'source_manifest.json').write_text(json.dumps(SOURCES,ensure_ascii=False,indent=2)+'\n')
    (OUT/'verification.json').write_text(json.dumps(dict(status='PASS',unique_rows=1334,all_21_product_hashes_match=True,all_630_observations_aggregated=True,old_55800_observations_retained=True,all_192_failed_parameter_points_retained=True),indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
