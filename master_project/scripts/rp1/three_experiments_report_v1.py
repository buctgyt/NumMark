"""Build report tables and BER figures from saved results, without experiments.

Runtime: an existing Python environment with NumPy and Matplotlib.
BER is recomputed from saved 64-bit decoder outputs; erasures count as errors.
"""
from pathlib import Path
from collections import defaultdict, Counter
import csv
import hashlib
import json
import os
import re
import statistics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_three_experiments_report_v1'
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(OUT / '.matplotlib'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

SOURCES = {}
METHOD_DISPLAY_NAMES = json.loads((ROOT / 'configs/rp1/method_display_names.json').read_text())
def display_name(value):
    return METHOD_DISPLAY_NAMES.get(str(value), {}).get('display_name', str(value))

ATTACKS = ['delete', 'update', 'replace', 'zero', 'multifaceted']
ATTACK_TITLES = ['Record deletion', 'Numeric-field update', 'Record replacement', 'Numeric-field zeroing', 'Combined attacks']
LEVELS = [10, 30, 50, 70, 90]


def track(p):
    p = ROOT / p
    SOURCES[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p


def js(p):
    return json.loads(track(p).read_text())


def read(p):
    with track(p).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT/name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        for r in rows:
            w.writerow({k:json.dumps(v, ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})


def fmt(x, digits=5):
    if x is None: return '—'
    if isinstance(x, str): return x
    if abs(x)<1e-14: return '0'
    return f'{x:.{digits}g}'


def span(a, digits=5):
    a = np.asarray(a, float)
    return fmt(a.min(),digits) if float(a.min())==float(a.max()) else f'{fmt(a.min(),digits)}～{fmt(a.max(),digits)}'


def table(headers, rows):
    def line(r): return '| ' + ' | '.join(display_name(x).replace('|','\\|') for x in r) + ' |'
    return '\n'.join([line(headers), line(['---']*len(headers))]+[line(r) for r in rows])+'\n'


def make_robustness():
    cfg = js('configs/rp1/covertype_robustness_repeated_v2/protocol.json')
    eligible = cfg['eligible']
    details=[]; baseline=[]; by=defaultdict(list); all_observations=0; erasure_records=0
    for method, credentials in eligible.items():
        for credential in credentials:
            path=f'results/rp1_covertype_robustness_repeated_v2/execution/{method}/r{credential}.json'
            r=js(path); source=js(r['source_record'])
            payload=np.unpackbits(np.frombuffer(bytes.fromhex(source['payload_hex']),dtype=np.uint8))
            b=js(f'results/rp1_covertype_robustness_v1/execution/{method}/none/0/r{credential}/record.json')
            assert b['validation']['detection_checks_pass']
            if method!='AK':
                assert len(payload)==64
                bits=np.array(b['positive']['bits'])
                err=float(np.mean(bits!=payload))
                assert np.isclose(err,b['positive']['message_ber'])
                baseline.append(dict(method=method,credential=credential,ber=err,
                    bit_length=len(payload),erasure_rate=float(np.mean(bits<0)),
                    mismatch_rate=float(np.mean((bits>=0)&(bits!=payload)))))
            for o in r['observations']:
                all_observations+=1
                if method=='AK':
                    assert o['ber'] is None and o['bits'] is None
                    continue
                bits=np.asarray(o['bits'])
                assert bits.shape==payload.shape and np.isin(bits,[-1,0,1]).all()
                erased=int(np.sum(bits<0)); mismatch=int(np.sum((bits>=0)&(bits!=payload)))
                ber=(erased+mismatch)/len(bits)
                assert np.isclose(ber,o['ber']) and erased==o['erasures']
                erasure_records+=erased>0
                row=dict(method=method,credential=credential,attack=o['attack'],level=o['level'],
                    attack_seed=o['attack_seed'],bit_length=len(bits),wrong_bits=mismatch,erased_bits=erased,
                    ber=ber,wrong_bit_fraction_of_message=mismatch/len(bits),erasure_rate=erased/len(bits),
                    detected=o['detected'],source_record=path)
                details.append(row);by[method,o['attack'],o['level']].append(row)
    names=[n for n in eligible if n!='AK']
    curves=[]
    for method in names:
        bb=[r for r in baseline if r['method']==method]
        for attack in ATTACKS:
            curves.append(dict(method=method,attack=attack,level=0,status='unattacked_baseline',
                credentials=len(bb),observations=len(bb),attack_seeds=0,
                ber_mean=float(np.mean([r['ber'] for r in bb])),ber_q10=float(np.quantile([r['ber'] for r in bb],.1)),
                ber_q90=float(np.quantile([r['ber'] for r in bb],.9)),
                mismatch_mean=float(np.mean([r['mismatch_rate'] for r in bb])),
                erasure_mean=float(np.mean([r['erasure_rate'] for r in bb]))))
            for level in LEVELS:
                rr=by[method,attack,level]
                if not rr:
                    assert method in cfg['unsupported'] and attack in ['delete','multifaceted']
                    curves.append(dict(method=method,attack=attack,level=level,status='unsupported_receiver',
                                       credentials=len(bb),observations=0,attack_seeds=0))
                    continue
                assert len(rr)==30*len(bb)
                for j in eligible[method]:
                    assert {r['attack_seed'] for r in rr if r['credential']==j}==set(range(30))
                values=[r['ber'] for r in rr]
                curves.append(dict(method=method,attack=attack,level=level,status='evaluated',
                    credentials=len(bb),observations=len(rr),attack_seeds=30,ber_mean=float(np.mean(values)),
                    ber_q10=float(np.quantile(values,.1)),ber_q90=float(np.quantile(values,.9)),
                    mismatch_mean=float(np.mean([r['wrong_bit_fraction_of_message'] for r in rr])),
                    erasure_mean=float(np.mean([r['erasure_rate'] for r in rr])),
                    detected=sum(r['detected'] for r in rr)))
    write('robustness_ber_details.csv',details);write('robustness_ber_curves.csv',curves)
    write('robustness_unattacked_ber.csv',baseline)
    assert all_observations==21900 and len(details)==21150
    coverage=[]
    for p in sorted((ROOT/'results/rp1_covertype_robustness_v1/execution').glob('*/none/0/r0/record.json')):
        method=p.parents[3].name
        # Every compatible method has three saved no-attack checks.
        rr=[js(p.parent.parent/f'r{i}'/'record.json') for i in range(3)]
        k=sum(r['validation']['detection_checks_pass'] for r in rr)
        coverage.append(dict(method=method,qualified_credentials=k,registered_credentials=3,
            ber_status='not_applicable_presence_detector' if method=='AK' else 'plotted' if k else 'baseline_not_qualified',
            unsupported_attacks=['delete','multifaceted'] if method in cfg['unsupported'] else []))
    assert len(coverage)==27
    write('robustness_method_coverage.csv',coverage)
    return cfg,curves,dict(attack_observations=all_observations,ber_observations=len(details),
        message_methods=len(names),message_credentials=len(baseline),observations_with_erasures=erasure_records,
        recomputed_ber_matches_saved=True,baseline_points_recomputed=True)


def plot_ber(cfg, curves):
    groups=[['QIM','Farfoura-PEE','Medical-CP','SCPW','SDHSW','WATERMILL','Li2005-adapted'],
            ['Gort2017-adapted','Zhang2011-numeric-adapted','ATBaM-adapted','Hu2009-numeric-adapted',
             'Zhou2007-BCH-core-adapted','Sardroudi2010-adapted']]
    colors=['#0072B2','#D55E00','#009E73','#CC79A7','#A87900','#56B4E9','#333333']
    markers=['o','s','^','D','v','P','X']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
        'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    figures=OUT/'figures';figures.mkdir(exist_ok=True)
    with PdfPages(figures/'robustness_ber_all_attacks.pdf') as pdf:
        for attack,title in zip(ATTACKS,ATTACK_TITLES):
            fig,axes=plt.subplots(1,2,figsize=(13.6,6.1),sharey=True)
            for group,ax in zip(groups,axes):
                absent=[]
                for name,color,marker in zip(group,colors,markers):
                    rr=sorted([r for r in curves if r['method']==name and r['attack']==attack],key=lambda r:r['level'])
                    if all(r['status']=='unsupported_receiver' for r in rr if r['level']>0):
                        absent.append(name.replace('-adapted',''));continue
                    x=[r['level'] for r in rr];y=[r.get('ber_mean',np.nan)*100 for r in rr]
                    label=name.replace('-numeric-adapted','').replace('-BCH-core-adapted','').replace('-adapted','')
                    ax.plot(x,y,'-'+marker,color=color,lw=1.7,ms=5,label=f'{label} (K={len(cfg["eligible"][name])})')
                ax.set_xticks([0,10,30,50,70,90]);ax.set_xlim(-2,93)
                ax.set_ylim(-2,102);ax.set_yticks([0,20,40,60,80,100]);ax.grid(alpha=.22)
                ax.set_xlabel('Attack intensity (% of original records)')
                ax.legend(loc='upper left',bbox_to_anchor=(0,-.18),frameon=False,ncol=2,fontsize=9.2)
                if absent:
                    ax.text(.03,.95,'Not evaluated (row-deletion interface):\n'+', '.join(absent),
                            transform=ax.transAxes,va='top',fontsize=8.8,wrap=True)
            axes[0].set_ylabel('BER including erasures (%)')
            fig.suptitle('Forest CoverType | '+title,fontsize=15)
            fig.subplots_adjust(left=.065,right=.98,top=.88,bottom=.32,wspace=.14)
            fig.text(.065,.025,'64 information bits; 512 records; 30 attack seeds per credential. K = qualified credentials.\n'
                     '0% uses measured baseline BER. Points are averages; straight segments, no smoothing. AK has no message BER.',fontsize=9)
            pdf.savefig(fig)
            fig.savefig(figures/f'ber_{attack}.png',dpi=180)
            fig.savefig(figures/f'ber_{attack}.svg')
            plt.close(fig)


def report_tables():
    hierarchy=track('docs/RP1_Three_Core_Experiments_Hierarchy.md').read_text()
    master=read('reports/rp1_interface_uses_v1/three_experiments_master.csv')
    uses=read('reports/rp1_interface_uses_v1/experiment2_main.csv')
    evaluated=[r for r in master if r['group']!='zero_watermark' and r['status'] in ('complete','evaluated_including_failures')]
    assert len(evaluated)==639
    # Parse only the explicitly numbered dataset table, retaining its source links.
    dataset_lines=hierarchy.split('## 1. 数据集表',1)[1].split('## 2. Baselines表',1)[0]
    datasets=[]
    for line in dataset_lines.splitlines():
        cells=[x.strip() for x in line.strip().strip('|').split('|')]
        if len(cells)==10 and cells[0].isdigit():
            datasets.append(dict(zip(['no','id','name','chinese','category','domain','source','format','task','methods'],cells)))
    assert len(datasets)==22
    write('datasets.csv',datasets)
    dataset_table=table(['序号','ID','数据集（中文名称）','类别','文件格式','数据来源','主要任务','已评价有失真方法'],[
        [d['no'],d['id'],d['name']+'（'+d['chinese']+'）',d['category'],d['format'],d['source'],d['task'],d['methods']] for d in datasets])
    baselines=[]
    for i,name in enumerate(sorted({r['method'] for r in master}),1):
        rr=[r for r in master if r['method']==name];zero=rr[0]['group']=='zero_watermark'
        complete=[r for r in rr if r['status'] in ('complete','evaluated_including_failures')]
        deg=sum('degenera' in r['status'] for r in rr)
        good=sum(r['experiment1_detected']=='3' for r in complete)
        baselines.append(dict(no=i,method=name,category='无失真（零水印）' if zero else '有失真',
            evaluated=len(complete),degenerate=deg,uncovered=22-len(complete)-deg,positive_3of3=good))
    write('baselines.csv',baselines)
    baseline_table=table(['序号','Baseline实现','类别','已评价数据集','未覆盖','编码退化','已评价中正例3/3'],[
        [r['no'],r['method'],r['category'],r['evaluated'],r['uncovered'],r['degenerate'],r['positive_3of3']] for r in baselines])
    compatibility=[]
    for d in datasets:
        rr=[r for r in evaluated if r['dataset']==d['id']];counts=Counter(int(r['experiment1_detected']) for r in rr)
        compatibility.append([d['id']+' '+d['name'],len(rr),counts[3],counts[1]+counts[2],counts[0],34-len(rr)])
    compatibility_table=table(['数据集','已评价','正例3/3','正例1/3或2/3','正例0/3','未覆盖'],compatibility)
    cost=read('reports/rp1_key_findings_analysis_v1/cost_all_scales.csv');growth=read('reports/rp1_key_findings_analysis_v1/cost_growth.csv')
    cost_rows=[];resources=[]
    for g in sorted(growth,key=lambda r:(r['kind'],r['method'])):
        name=g['method'];a=next(r for r in cost if r['method']==name and r['rows']=='2048')
        b=next(r for r in cost if r['method']==name and r['rows']=='65536');raw=js(b['source_record'])
        ek,dk=('embedding','detection') if g['kind']=='direct' else ('registration','verification')
        ram=raw.get('rss_sampled_peak_bytes',0)/2**20
        aux=raw.get('side_bytes',0)/1024
        pos=raw['positive_results'][0];threshold=raw.get('historical_threshold')
        accept=bool(pos['score']>=threshold) if threshold is not None else pos.get('accepted',pos.get('full_message'))
        cost_rows.append([name,g['information_bits'],fmt(float(a[ek+'_median_ms']),6),fmt(float(a[dk+'_median_ms']),6),
            fmt(float(b[ek+'_median_ms']),6),fmt(float(b[dk+'_median_ms']),6),f'{ram:.1f}',f'{aux:.2f}','是' if accept else '否'])
        resources.append(dict(method=name,kind=g['kind'],rows=65536,core_first_ms=float(a[ek+'_median_ms']),
            core_second_ms=float(a[dk+'_median_ms']),core_first_65536_ms=float(b[ek+'_median_ms']),
            core_second_65536_ms=float(b[dk+'_median_ms']),rss_sampled_peak_MiB=ram,side_KiB=aux,
            positive_accepted_diagnostic=accept,original_reference_bytes=raw.get('original_reference_bytes'),
            training_fit_bytes=raw.get('training_fit_bytes'),source_record=b['source_record']))
    write('cost_summary.csv',resources)
    cost_table=table(['方法','信息位','2,048行嵌入/注册ms','2,048行检测/核验ms','65,536行嵌入/注册ms','65,536行检测/核验ms','采样峰值MiB','辅助KiB','末档正例诊断'],cost_rows)
    task_rows=[];task_details=[]
    for d in datasets:
        did=d['id']
        if did in ('D04','D25'):continue
        rows=[r for r in evaluated if r['dataset']==did]
        q=next(r for r in rows if r['method']=='QIM');metric=q['experiment2_primary_metric']
        before=np.array(json.loads(q['represented_primary']));after=np.array(json.loads(q['watermarked_primary']))
        f1=metric=='macro_f1';delta=(after-before)*(100 if f1 else 1)
        scored=next(r['scoring_scope'] for r in uses if r['dataset']==did and r['method']=='QIM' and r['module']=='primary')
        extremes=[]
        for r in rows:
            b=np.array(json.loads(r['represented_primary']));a=np.array(json.loads(r['watermarked_primary']))
            v=(b-a)*100 if f1 else (a-b)/b*100
            extremes.append((float(v.max()),r['method']))
        worst,name=max(extremes)
        result='未观察到主指标退化' if worst<=0 else f'{name}：{fmt(worst)}'+('个百分点' if f1 else '%相对RMSE')
        task_rows.append([did+' '+d['name'],'macro-F1' if f1 else 'RMSE',span(before),span(delta)+('个百分点' if f1 else '原单位'),
                          q['experiment1_detected']+'/3',str(json.loads(q['support_samples'])[0])+'/'+scored,result])
        task_details.append(dict(dataset=did,dataset_name=d['name'],metric=metric,qim_baseline=before.tolist(),
            qim_after=after.tolist(),qim_signed_change=delta.tolist(),change_unit='F1百分点' if f1 else '原任务单位',
            largest_primary_deterioration=worst,worst_method=name,worst_unit='F1百分点' if f1 else '相对RMSE百分比',
            qim_support=json.loads(q['support_samples']),qim_scoring_scope=scored))
    write('downstream_task_summary.csv',task_details)
    task_table=table(['数据集','主指标','QIM表示对照','QIM水印增量','正例检测','QIM嵌入/评分记录','全方法中最大主指标退化'],task_rows)
    return dict(datasets=dataset_table,baselines=baseline_table,compatibility=compatibility_table,
                cost=cost_table,tasks=task_table),datasets,uses


def main():
    cfg,curves,verification=make_robustness()
    plot_ber(cfg,curves)
    tables,datasets,uses=report_tables()
    robust=[]
    for method in cfg['eligible']:
        if method=='AK':continue
        b=next(r['ber_mean'] for r in curves if r['method']==method and r['level']==0)
        vals=[]
        for attack in ATTACKS:
            r=next(r for r in curves if r['method']==method and r['attack']==attack and r['level']==90)
            vals.append('接口不支持' if r['status']=='unsupported_receiver' else f"{100*r['ber_mean']:.2f}")
        robust.append([method,len(cfg['eligible'][method]),f'{100*b:.2f}',*vals])
    tables['ber90']=table(['方法','K','无攻击BER%','删除90%','更新90%','替换90%','置零90%','组合90%'],robust)
    (OUT/'generated_tables.json').write_text(json.dumps(tables,ensure_ascii=False,indent=2)+'\n')
    (OUT/'compatibility_by_dataset.md').write_text('# 各数据集水印兼容性结果\n\n'
        '只统计有失真实现的正确凭据接受次数；3/3不是负例合格声明。\n\n'+tables['compatibility'])
    report=ROOT/'docs/RP1_Three_Core_Experiments_Report.md'
    # This legacy exporter must not restore count-based tables in the current report.
    # Rebuild its quantitative view with metrics_presentation_v2.py instead.
    if report.exists() and not (ROOT/'reports/rp1_metrics_presentation_v2/report.md').exists():
        text=report.read_text()
        for key in ['datasets','baselines','cost','tasks','ber90']:
            pattern=rf'<!-- BEGIN table:{key} -->.*?<!-- END table:{key} -->'
            assert len(re.findall(pattern,text,re.S))==1,key
            replacement=f'<!-- BEGIN table:{key} -->\n\n{tables[key]}\n<!-- END table:{key} -->'
            text=re.sub(pattern,lambda _:replacement,text,flags=re.S)
        report.write_text(text)
    track(Path(__file__))
    verification.update(source_sha256=SOURCES,new_embeddings=0,new_model_training=0,new_attacks=0,
        date='2026-10-28',plot_definition='BER=(wrong bits+erased bits)/64; arithmetic mean over K*30 records; actual baseline at0%',
        plots=5,source_interval_definition='q10/q90 are descriptive quantiles, not confidence intervals')
    if report.exists(): verification['report_sha256']=hashlib.sha256(report.read_bytes()).hexdigest()
    (OUT/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
    (OUT/'README.md').write_text('''# 三个核心实验汇报：表格与BER图

主文档：[RP1三个核心实验汇报](../../docs/RP1_Three_Core_Experiments_Report.md)。

| 文件 | 内容 |
| --- | --- |
| [datasets.csv](datasets.csv) | 22个数据集及来源、格式、任务 |
| [baselines.csv](baselines.csv) | 40种实现的类别与覆盖情况 |
| [compatibility_by_dataset.md](compatibility_by_dataset.md) | 各数据集正例检测结果 |
| [cost_summary.csv](cost_summary.csv) | 33项方法共同规模核心耗时、内存、辅助信息与正例诊断 |
| [downstream_task_summary.csv](downstream_task_summary.csv) | 20个机器学习主任务的展示结果 |
| [robustness_method_coverage.csv](robustness_method_coverage.csv) | 27项Forest兼容方法的攻击资格与BER适用性 |
| [robustness_unattacked_ber.csv](robustness_unattacked_ber.csv) | 33组消息型凭据的真实无攻击BER |
| [robustness_ber_curves.csv](robustness_ber_curves.csv) | 每个方法、攻击、强度的均值和经验分位数；缺失保留状态 |
| [robustness_ber_details.csv](robustness_ber_details.csv) | 21,150条解码结果逐位复算的判错、擦除与BER |
| [五类攻击PDF](figures/robustness_ber_all_attacks.pdf) | 横轴攻击强度，纵轴含擦除BER百分比；同目录有PNG、SVG |
| [verification.json](verification.json) | 输入哈希、BER一致性及文档版本 |

生成命令：`/home/gaoyutao/miniconda3/envs/faiss_env/bin/python scripts/rp1/three_experiments_report_v1.py`。
使用已有包含NumPy和Matplotlib的环境；不安装或修改项目实验环境。脚本读取已有数据、生成图表，并替换汇报文档中标记的表格段落。没有新增嵌入、模型训练或攻击。图表分位数不是置信区间，BER包含擦除位，AK无消息BER。
''')
    print(json.dumps({k:v for k,v in verification.items() if k!='source_sha256'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
