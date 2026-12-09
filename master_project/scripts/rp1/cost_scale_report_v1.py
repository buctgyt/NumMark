"""Survey-style timing tables/plots; diagnostic detection is not recertification."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse,csv,json,statistics,hashlib

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/rp1_cost_scale_v1';REPORT=ROOT/'reports/rp1_cost_scale_v1'
CFG=ROOT/'configs/rp1/cost_scale_v1/protocol.json'


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def csvwrite(p,rr):
    keys=list(dict.fromkeys(k for r in rr for k in r))
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rr:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})
def fmt(x):return '—' if x is None else f'{x:.5g}' if isinstance(x,float) else str(x)
def table(rr,keys):return '\n'.join(['|'+'|'.join(b for a,b in keys)+'|','|'+'|'.join('---' for _ in keys)+'|']+['|'+'|'.join(fmt(r.get(a)).replace('|','\\|') for a,b in keys)+'|' for r in rr])


def build():
    REPORT.mkdir(parents=True,exist_ok=True);cfg=read(CFG);rr=[];timings=[];records=[];limits=[]
    for name in cfg['direct_methods']+cfg['zero_methods']:
        for n in cfg['sizes']:
            path=OUT/'execution'/name/str(n)/'record.json'
            if not path.exists():continue
            r=read(path);records.append((path,r));st=defaultdict(list)
            for i,t in enumerate(r.get('timings',[])):
                st[t['stage']].append(t)
                timings.append(dict(method=name,kind=r['kind'],rows=n,sequence=i,**t,cell_status=r['status'],source=str(path.relative_to(ROOT))))
            row=dict(method=name,kind=r['kind'],rows=n,numeric_MB=n*80/1e6,status=r['status'],
                message_bits=r.get('information_bits'),side_bytes=r.get('side_bytes'),original_reference_bytes=r.get('original_reference_bytes'),
                coded_bits=r.get('embedding_diagnostics',{}).get('coded_bits',r.get('parameters',{}).get('coded_bits')),
                declared_processing_limits={k:v for k,v in r.get('parameters',{}).items() if k in ('support_scalars','nw','max_cells','max_sweeps','search_iterations','groups')},
                reported_processing_counts={k:v for k,v in r.get('embedding_diagnostics',{}).items() if k in ('selected_cells','committed_cells','selected_rows','key_cells','valid_count','eligible_rows')},
                training_fit_bytes=r.get('training_fit_bytes',0),representation_bytes=r.get('representation_bytes'),
                modified_cells=r.get('modified_cells'),modified_rows=r.get('modified_rows'),modified_fraction=r.get('modified_fraction',0 if r['kind']=='zero' else None),
                nrmse=r.get('watermark_nrmse',0 if r['kind']=='zero' else None),
                field_pass=r.get('field_pass'),budget_pass=r.get('budget_pass'),projection_changed_cells=r.get('projection_changed_cells'),
                peak_algorithm_RSS_MiB=r.get('rss_sampled_peak_bytes',0)/2**20 if 'rss_sampled_peak_bytes' in r else None,
                added_algorithm_RSS_MiB=r.get('rss_increment_bytes',0)/2**20 if 'rss_increment_bytes' in r else None,
                process_peak_RSS_MiB=r.get('process_peak_rss_bytes',0)/2**20 if 'process_peak_rss_bytes' in r else None,
                deterministic_output=r.get('deterministic_output'),deterministic_side=r.get('deterministic_side'),
                parameters=r.get('parameters'),capability=r.get('capability'),embedding_diagnostics=r.get('embedding_diagnostics'),
                input_sha256=r.get('input_sha256'),indices_sha256=r.get('indices_sha256'),
                source=str(path.relative_to(ROOT)),reason=r.get('reason'),failed_stage=r.get('failed_stage'))
            for stage in ['data_read','representation_setup','subset_preprocess','embedding_initialization','embedding','projection','receiver_initialization','detection','registration','verification','side_serialize','certificate_serialize']:
                a=st.get(stage,[])
                complete=len(a)==(1 if stage in ('data_read','representation_setup','subset_preprocess') else 3) and r['status']=='complete'
                row[stage+'_timed_calls']=len(a)
                for k in ('median','min','max'):
                    row[stage+'_'+k+'_ms']=(getattr(statistics,'median') if k=='median' else min if k=='min' else max)([t['wall_seconds']*1000 for t in a]) if complete else None
                row[stage+'_cpu_median_ms']=statistics.median(t['cpu_seconds']*1000 for t in a) if complete else None
            if r['status']=='complete':
                for label,names in [('embedding_with_init_projection',['embedding_initialization','embedding','projection']),('detection_with_init',['receiver_initialization','detection'])]:
                    if all(len(st[k])==3 for k in names):row[label+'_median_ms']=statistics.median(sum(st[k][i]['wall_seconds'] for k in names)*1000 for i in range(3))
                pos=r['positive_results'];d=pos[0];threshold=r.get('historical_threshold')
                row['positive_score']=d.get('score');row['historical_threshold']=threshold
                row['positive_accepts_fixed_threshold']=bool(d['score']>=threshold) if threshold is not None else d.get('accepted',d.get('full_message'))
                row['full_message']=d.get('payload_match',d.get('full_message')) if r.get('information_bits',0)>0 else None
                row['message_ber']=d.get('message_ber')
                nd=r['diagnostics']
                for k in ('unmarked','other_content','wrong_key'):
                    a=nd.get(k,{})
                    row[k+'_score']=a.get('score')
                    row[k+'_accepted']=bool(a['score']>=threshold) if threshold is not None and isinstance(a.get('score'),(float,int)) else a.get('accepted',a.get('full_message'))
                row['diagnostic_warning']='single clean/other/wrong-key observations; no size-specific calibration or FPR certificate'
            else:
                limits.append(dict(method=name,kind=r['kind'],rows=n,status=r['status'],stage=r.get('failed_stage'),reason=r.get('reason'),source=row['source']))
            rr.append(row)
    csvwrite(REPORT/'main_table.csv',rr);csvwrite(REPORT/'timing_details.csv',timings)
    csvwrite(REPORT/'structural_incompatibility.csv',[dict(method=k,dataset='D24',reason=v) for k,v in cfg['incompatible'].items()])
    common=[r for r in rr if r['rows']==cfg['common_rows']];csvwrite(REPORT/'common_scale.csv',common)
    if limits:csvwrite(REPORT/'execution_limits.csv',limits)
    # Explicitly link historical uses without asserting a matched new task run.
    with (ROOT/'reports/rp1_use_unified_v1/use_impact_main_table.csv').open(encoding='utf-8-sig') as f:
        old={r['method']:r for r in csv.DictReader(f) if r['dataset']=='D24'}
    joined=[]
    for r in common:
        s=old[r['method']]
        joined.append(dict(**{k:r.get(k) for k in ('method','kind','rows','status','message_bits','embedding_median_ms','detection_median_ms','registration_median_ms','verification_median_ms','side_bytes','modified_fraction','positive_score','positive_accepts_fixed_threshold')},
            historical_embedding_support=s.get('support_samples',s.get('registration_support')),historical_detection=s.get('detection_pass'),
            historical_full_task_watermark_change=s.get('full_watermark_primary_degradation'),historical_affected_task_change=s.get('affected_watermark_primary_degradation'),
            historical_scored_rows=s.get('full_scored_samples'),historical_source_records=s.get('records'),
            relation='historical utility context only; cost uses new input size and first fixed credential, no new task evaluation and no matched tradeoff claim'))
    csvwrite(REPORT/'cost_and_existing_use_context.csv',joined)
    growth=[]
    for name in cfg['direct_methods']+cfg['zero_methods']:
        points=sorted([r for r in rr if r['method']==name and r['status']=='complete'],key=lambda r:r['rows'])
        if len(points)<2:continue
        a,b=points[0],points[-1];ek='embedding_median_ms' if a['kind']=='direct' else 'registration_median_ms';dk='detection_median_ms' if a['kind']=='direct' else 'verification_median_ms'
        growth.append(dict(method=name,kind=a['kind'],first_rows=a['rows'],last_rows=b['rows'],input_growth=b['rows']/a['rows'],
            first_embed_or_register_ms=a[ek],last_embed_or_register_ms=b[ek],embed_or_register_growth=b[ek]/a[ek],
            first_detect_or_verify_ms=a[dk],last_detect_or_verify_ms=b[dk],detect_or_verify_growth=b[dk]/a[dk],
            first_modified_fraction=a['modified_fraction'],last_modified_fraction=b['modified_fraction'],
            interpretation='Endpoint ratios describe this implementation/configuration, not asymptotic algorithm complexity'))
    csvwrite(REPORT/'scale_growth.csv',growth)
    stat=Counter(r['status'] for r in rr)
    summary=dict(status='complete' if len(rr)==231 else 'partial',planned=231,registered=len(rr),counts=dict(stat),
        common_scale_rows=cfg['common_rows'],common_scale_counts=dict(Counter(r['status'] for r in common)),
        successful_core_embed_or_register_calls=sum(r['status']=='complete' for r in rr)*3,
        direct_complete=sum(r['status']=='complete' and r['kind']=='direct' for r in rr),zero_complete=sum(r['status']=='complete' and r['kind']=='zero' for r in rr),
        failed_determinism=[(r['method'],r['rows']) for r in rr if r['status']=='complete' and (not r['deterministic_output'] or not r['deterministic_side'])],
        records={str(p.relative_to(ROOT)):sha(p) for p,_ in records},protocol_sha256=sha(CFG),new_task_training=0,new_task_inference=0,new_attacks=0)
    write_json= lambda p,v:p.write_text(json.dumps(v,ensure_ascii=False,indent=2))
    write_json(OUT/'summary.json',summary)
    show=[]
    for r in common:
        show.append(dict(method=r['method'],kind='直接' if r['kind']=='direct' else '零水印',status=r['status'],
            bits=r['message_bits'],embed=r.get('embedding_median_ms',None) if r['kind']=='direct' else r.get('registration_median_ms'),
            detect=r.get('detection_median_ms',None) if r['kind']=='direct' else r.get('verification_median_ms'),
            initialize=r.get('receiver_initialization_median_ms') if r['kind']=='direct' else None,
            score=r.get('positive_score'),message=r.get('full_message'),aux=r['side_bytes'],modified=r['modified_fraction']))
    report=f'''# Forest CoverType计算成本与输入规模实验

## Material Passport
类型：本地运行时间测量及已保存输出复核。参考2022综述III.A/IV.A，表9/12及图3/6；不声称复现原文Java运行时间或276—2237MB数据规模。本轮不训练模型、不推理任务、不做攻击。

## 范围与当前完成情况

27种兼容直接水印＋6种零水印，7档输入，共231个登记组合。当前登记{len(rr)}项，状态：{dict(stat)}。另7种直接方法因缺少所需时间/空间/ECG结构未纳入Forest CoverType计时，沿用原不兼容依据，不改造成任意表格算法。

数据为真实验证记录的嵌套子集：1024、2048、4096、8192、16384、32768、65536行；10个数值字段，原生整数，实际float64输入0.08192—5.24288MB。44个保护类别字段及标签不属于计时载荷。没有复制记录扩容；没有把本批称为全量581012条数据实验。

## 统一计时协议

- 同一CPU核{cfg['cpu']}，单线程BLAS/OpenMP，串行测量；同规模方法执行顺序预先随机化。机器：{cfg['cpu_model']}。共享机器不能保证其他进程完全不干扰，CPU时间、墙钟时间和三次范围同时保存。
- 每档同一输入、同一密钥、同一消息重复计时3次，报告中位数与最小/最大值。不是三组独立嵌入凭据。每组只保留第一份成品与侧信息，核对三次输出哈希；不产生三套重复任务产物。
- 直接水印分别计时：数据读取、表示准备、子集编码、方法初始化、嵌入、预算投影、侧信息序列化、接收端初始化、单次正例检测。图表核心时间不含读取、负例检测、落盘和任务计算；初始化加算法时间另表保留。
- 接收端重新构造，内部位置缓存不从嵌入对象继承；仅明确需要原始数据的方法在检测时访问原始矩阵。构造阶段使用接收数据。没有用缓存命中时间冒充第一次检测。
- 零水印注册整个当前数值子集，取消的是旧实验的注册输入截取，不改变算法。注册、单次自身核验、证书序列化分开计时；不运行鲁棒性扫描。
- 原训练表示和Medical-CP已有训练拟合结果复用。其拟合成本不在每次嵌入中重复计入，预处理/训练辅助字节单列；图中时间不是包含训练准备的端到端总成本。
- 主图按输入记录数连接实测点，无插值平滑。对存在性/消息方法、不同消息量、原始数据访问和辅助信息分别登记，不提供无条件总排名。
- 单次调用60秒、单组合300秒、进程RSS4GiB为运行上限。实际超限才终止；更大规模登记未运行，不伪造为曲线上的耗时点。

## 2048行共同规模主表

时间单位ms。嵌入/注册与检测/核验为核心调用中位数；初始化另列。检测分数是原始输出；完整消息恢复不适用于存在性方法。

'''+table(show,[('method','方法'),('kind','类别'),('status','状态'),('bits','消息位'),('embed','嵌入/注册ms'),('detect','检测/核验ms'),('initialize','接收初始化ms'),('score','检测分数'),('message','完整消息'),('aux','侧信息字节'),('modified','修改单元比例')])+'''

## 规模增长对照

下表只列机制差异明显的示例，全部33方法见[规模增长表](scale_growth.csv)。倍数来自各方法最小与最大已完成规模；若最小规模容量不足，起点另标。变化不等于算法复杂度证明，平坦曲线尤其需要结合处理上限。

'''+table([r for r in growth if r['method'] in ('QIM','AK','HGW','TabularMark','Gort2017-adapted','Camara2014-adapted','CuiXu2020-adapted','Shehab')],[('method','方法'),('first_rows','起点行数'),('last_rows','终点行数'),('input_growth','输入倍数'),('embed_or_register_growth','嵌入/注册耗时倍数'),('detect_or_verify_growth','检测/核验耗时倍数'),('first_modified_fraction','起点修改比例'),('last_modified_fraction','终点修改比例')])+'''

## 检测、处理范围与用途的解释

计时成功不等于水印检测通过。直接水印沿用原r0阈值作描述性规模迁移诊断；未在每档新校准，只检查一个正确凭据、未水印对照、不同内容和一个错误密钥。因此不能声称本批满足原完整负例协议或新的误接受率上界。逐项见main_table.csv及原record.json。

HGW保留最多16384个标量位置，TabularMark保留最多1000个标量位置等原生参数；其他方法保留原分组/搜索上限。输入大小、参数、真实修改单元/记录数和比例同时报告。没有统一逐语句扫描计数，不能将修改数当扫描量；低增长曲线只解释为当前实现和配置的成本。

峰值内存分为算法阶段10ms采样RSS及整个工作进程高水位RSS。算法采样包含初始化、序列化和诊断调用，不能解释成某个核心函数的独立峰值；短暂峰值可能未被采样，整体高水位作为补充。

现有分类用途通过[cost_and_existing_use_context.csv](cost_and_existing_use_context.csv)关联。该列保留历史输入规模、检测及任务变化；本批改变了输入规模，不能把历史任务变化当成本批新成品的任务结果，也不据此绘制伪配对的成本—精度权衡曲线。

## 文件

- [231项规模主表](main_table.csv)；[2048行共同规模](common_scale.csv)；[逐次计时](timing_details.csv)。
- [嵌入/生成与检测规模曲线](time_scale_curves.pdf)；[内存和修改比例](resource_scope_curves.pdf)。
- [协议](../../configs/rp1/cost_scale_v1/protocol.json)；[输入索引](../../configs/rp1/cost_scale_v1/mapping.json)；[执行汇总](../../results/rp1_cost_scale_v1/summary.json)。
- [运行边界](execution_limits.csv)；[7项结构不兼容方法](structural_incompatibility.csv)；[复核](../../results/rp1_cost_scale_v1/verification.json)。

再生成表格：`.venv/bin/python scripts/rp1/cost_scale_report_v1.py build`。图使用有matplotlib的环境执行同脚本的plot子命令；不重新嵌入。
'''
    (REPORT/'report.md').write_text(report)
    verified=OUT/'verification.json'
    if verified.exists():
        v=read(verified)
        with (REPORT/'report.md').open('a') as f:
            f.write(f'\n## 完成后的核验\n\n{v["record_count"]}个登记记录、{v["completed_input_checks"]}个已完成输入对应、{v["artifact_hash_checks"]}个成品/侧信息哈希、{v["stage_count_checks"]}项计时阶段次数检查通过；在2048与65536条上对全部33方法重放{v["endpoint_positive_replays"]}次原生检测/核验，分数与消息结果一致。未重新嵌入、未运行任务模型。来源文件{v["frozen_source_files"]}项核对通过。时间本身受运行环境影响，不声称精确重现每个耗时值。\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='records'},ensure_ascii=False,indent=2))


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    with (REPORT/'main_table.csv').open(encoding='utf-8-sig') as f:rr=list(csv.DictReader(f))
    cfg=read(CFG);names=cfg['direct_methods'];groups=[names[i:i+7] for i in range(0,len(names),7)]+[cfg['zero_methods']]
    for filename,resource_plot in [('time_scale_curves',False),('resource_scope_curves',True)]:
        with PdfPages(REPORT/(filename+'.pdf')) as pdf:
            for i,group in enumerate(groups):
                iszero=group==cfg['zero_methods'];fig,axes=plt.subplots(1,2,figsize=(13,5.3))
                for method in group:
                    data=sorted([r for r in rr if r['method']==method and r['status']=='complete'],key=lambda r:int(r['rows']))
                    if not data:continue
                    for j,ax in enumerate(axes):
                        if resource_plot:key='peak_algorithm_RSS_MiB' if j==0 else 'modified_fraction'
                        else:key=(('registration' if iszero else 'embedding') if j==0 else ('verification' if iszero else 'detection'))+'_median_ms'
                        data2=[r for r in data if r.get(key) not in ('',None)]
                        xx=[int(r['rows']) for r in data2];yy=[float(r[key]) for r in data2]
                        line,=ax.plot(xx,yy,'o-',markersize=4,label=method)
                        if not resource_plot:
                            lo=[float(r[key.replace('median','min')]) for r in data2];hi=[float(r[key.replace('median','max')]) for r in data2]
                            ax.fill_between(xx,lo,hi,color=line.get_color(),alpha=.12)
                for j,ax in enumerate(axes):
                    ax.set_xscale('log',base=2);ax.set_xticks(cfg['sizes'],[str(n) for n in cfg['sizes']],rotation=40);ax.grid(alpha=.25);ax.set_xlabel('Real validation records (10 numeric fields)')
                    if resource_plot:ax.set_ylabel('Sampled algorithm RSS (MiB)' if j==0 else 'Actually modified numeric-cell fraction')
                    else:ax.set_yscale('log');ax.set_ylabel(('Registration' if iszero else 'Embedding')+' time (ms)' if j==0 else ('Self-verification' if iszero else 'Detection')+' time (ms)')
                axes[0].legend(fontsize=8);fig.suptitle(('Zero watermark' if iszero else 'Direct numerical watermark')+f' — group {i+1}\n'+('RSS includes diagnostics; modification fraction is not scan coverage' if resource_plot else 'Fresh receiver; median of 3 same-input runs; shading=min/max, not CI'))
                fig.tight_layout();pdf.savefig(fig)
                fig.savefig(REPORT/f'{filename}_{i+1}.png',dpi=140);plt.close(fig)
    print('PLOTS_READY')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['build','plot']);a=p.parse_args();build() if a.action=='build' else plot()
