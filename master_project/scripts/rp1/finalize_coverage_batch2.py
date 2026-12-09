"""Record verified batch evidence, candidate decision and current navigation."""
import json,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark.common import dump,sha256
OUT=ROOT/'results/rp1_coverage_batch2'
def read(p):return json.loads(Path(p).read_text())
def update(p,fn):
    path=ROOT/p;path.write_text(fn(path.read_text()))
def insert(text,paragraph):
    title,body=text.split('\n',1);return title+'\n\n'+paragraph+'\n'+body
def main():
    v=read(OUT/'verification.json');d=read(OUT/'development_verification.json')
    assert v['verified'] and v['cases']==96 and v['tasks']==72 and d['verified'] and d['cases']==144
    assert read(OUT/'preservation.json')['unchanged']
    link='[第二批覆盖与对照报告](../results/rp1_coverage_batch2/report.md)'
    science='[EuroSAT／PDEBench真实预检](../results/rp1_scientific_precheck_v1/report.md)'
    summary='第二批已接入NSHGW、SDHSW、B2Mark、WGTD，批次接口累计12/33项。96项校准／验证和144项开发／配对记录完成重放，55项测试通过；两类新增科学数据均完成小样本预检，接入顺序待用户选择。正式12方法同协议主表仍待统一冻结。'
    update('docs/RP1_Benchmark_Master_Plan.md',lambda s:insert(s.replace('版本：1.4','版本：1.5'),
          '最新进展：'+link+'；'+science+'。'+summary))
    update('docs/RP1_Benchmark_Master_Plan.md',lambda s:s.replace('最新结果：[第一批覆盖扩展报告]','前一批结果：[第一批覆盖扩展报告]',1))
    update('docs/RP1_Benchmark_Master_Plan.md',lambda s:s.replace('**下一步依据本批缺口扩展：**优先做WATERMILL消息位覆盖、Sion消息量／预算、Shehab搜索预算／数值尺度的开发集对照，并处理TAB-DRW非有限数值；失败原配置保留。继续接入其余兼容方法，科学数据方面保留EuroSAT与PDEBench并列候选，完成两类真实预检后决定顺序。Bike Sharing本批修改的是派生特征表，若扩展到原始时间序列发布，需另加跨行滞后一致性协议。',
          '**下一步优先统一比较条件：**整理12项已接入方法的共同开发、校准、验证支持与预算，形成同协议主表；第二批对照已完成，原失败配置继续保留。余下21项按机制和输入条件接入。EuroSAT与PDEBench已有真实小样本预检，接入顺序等待用户选择。Bike Sharing当前仍为派生特征表，原始时间序列发布的一致性协议另行登记。'))
    update('README.md',lambda s:insert(s,'最新完成：'+summary+' [第二批报告](results/rp1_coverage_batch2/report.md)；[科学数据预检](results/rp1_scientific_precheck_v1/report.md)。'))
    update('README.md',lambda s:s.replace('新批次入口已支持8项方法：原5项包装＋Sion、WATERMILL、Shehab；通用CLI仍保留原5项列表。',
          '新批次接口累计支持12项：原5项包装、首批3项以及NSHGW／SDHSW／B2Mark／WGTD；通用CLI仍保留原5项列表。').replace('其余25项尚待接入新批次接口','其余21项尚待接入新批次接口'))
    update('README.md',lambda s:s.replace('| 查看最新覆盖扩展与分组比较 | [本批报告](results/rp1_coverage_batch1/report.md)、[统一主表](results/rp1_coverage_batch1/grouped_comparison.csv)、[协议](docs/RP1_Coverage_Batch1_Protocol.md) |',
          '| 查看最新覆盖扩展与分组比较 | [第二批报告](results/rp1_coverage_batch2/report.md)、[分组表](results/rp1_coverage_batch2/grouped_comparison.csv)、[第一批报告](results/rp1_coverage_batch1/report.md) |'))
    update('docs/README.md',lambda s:s.replace('- [RP1 Benchmark总体研究与实施规划]',
          '- [第二批方法覆盖与针对性对照](../results/rp1_coverage_batch2/report.md)：累计12项接口、96项校准／验证和144项开发／配对重放；[两类科学数据预检](../results/rp1_scientific_precheck_v1/report.md)等待接入顺序选择。\n- [RP1 Benchmark总体研究与实施规划]',1))
    update('docs/RP1_Experimental_Results_Overview.md',lambda s:insert(s.replace('结果版本1.38','结果版本1.39'),
          '**第二批覆盖与针对性对照：**'+link+'。新增NSHGW检测为信用卡0/3、单车3/3、OISST3/3；SDHSW为3/3、3/3、0/3；B2Mark均0/3；WGTD为0/3、2/3、3/3。96项主记录均形成成品和评分，开发与配对各72项保留数值失败和容量不兼容。Sion在OISST的16位／15刻度变体3/3通过，但伴随24—53个网格点日MHW变化；TAB-DRW稳定变体消除了非有限成品，检测仍0/3。第二批OISST开发4点、校准4点、验证24点，不能与首批不同校准支持直接拼接为严格12方法排名。'))
    update('docs/RP1_Benchmark_Stage3_Framework.md',lambda s:insert(s,
          '> 第二批模块：'+link+'。新增适配器在coverage2_methods.py；开发网格、同密钥对照和主批次分别使用coverage2_development.py、coverage2_paired_controls.py、run_coverage_batch2.py。完整复核使用verify_coverage_batch2.py main或development，显式区分记录结构。批次接口累计12项；历史通用CLI仍是5项。'))
    update('docs/RP1_Benchmark_Stage2_Candidates.md',lambda s:insert(s,
          '> 两类科学数据均已有'+science+'：EuroSAT读取60幅13波段GeoTIFF并完成空间组小型分类检查；PDEBench读取1轨迹2时间帧及求解器配置，完成帧持久性检查。正式数据适配和完整模型基线仍待完成，接入优先级等待用户选择。'))
    update('docs/Project_Architecture.md',lambda s:insert(s,
          '第二批位置：算法在src/watermark/benchmark/coverage2_methods.py，协议在configs/rp1/coverage_batch2/，开发／配对／校准／验证和复核在results/rp1_coverage_batch2/；'+link+'提供统一导航。两类科学预检在results/rp1_scientific_precheck_v1/，原始有限样本和分段缓存分别在data/raw/eurosat_precheck/与data/raw/pdebench_precheck/；读取依赖隔离于artifacts/scientific_precheck_deps/。'))
    p=ROOT/'configs/project_layout.json';j=read(p);b=j['benchmark_framework']
    b['connected_adapters']=['AK','QIM','HGW','TabularMark','TAB-DRW','Sion','WATERMILL','Shehab','NSHGW','SDHSW','B2Mark','WGTD']
    b['remaining_registered_methods']=21;b['scope']='two coverage batches complete; strict common 12-method protocol pending'
    b['coverage_batch2']=dict(entry='scripts/rp1/run_coverage_batch2.py',adapter='src/watermark/benchmark/coverage2_methods.py',
         protocol='configs/rp1/coverage_batch2/protocol.json',report='results/rp1_coverage_batch2/report.md',
         verification='results/rp1_coverage_batch2/verification.json',development_verification='results/rp1_coverage_batch2/development_verification.json',
         development_records=144,main_records=96,task_artifacts=72)
    b['scientific_precheck']=dict(report='results/rp1_scientific_precheck_v1/report.md',decision='awaiting_user_priority',datasets=['D06','D07'])
    dump(p,j)
    p=ROOT/'configs/rp1/benchmark_redesign_v1/stage2_candidates.json';j=read(p);j['version']='1.4'
    for e in j['datasets']:
        if e['id'] in ['D01','D03','D04']:e['coverage_batch2']='results/rp1_coverage_batch2/report.md'
        if e['id'] in ['D06','D07']:e.update(status='real_small_sample_precheck_complete_formal_adapter_pending',
              evidence='results/rp1_scientific_precheck_v1/report.md',priority='awaiting_user_after_both_prechecks')
    j['decisions'].append(dict(id='D2',question='First additional scientific dataset after real prechecks?',
          status='awaiting_user_reply',recommended='D06',options=['D06','D07','retain_both_defer'],both_retained=True,
          evidence='results/rp1_scientific_precheck_v1/report.md'))
    j['next_work']='Unify the 12 connected methods under a common calibration/development protocol; retain failed variants; remaining21 adapters pending. Await user priority between D06/D07 after both real prechecks.'
    dump(p,j)
    docs=[ROOT/p for p in ['README.md','docs/README.md','docs/RP1_Benchmark_Master_Plan.md','docs/RP1_Experimental_Results_Overview.md',
       'docs/RP1_Benchmark_Stage2_Candidates.md','docs/RP1_Benchmark_Stage3_Framework.md','docs/Project_Architecture.md',
       'configs/project_layout.json','configs/rp1/benchmark_redesign_v1/stage2_candidates.json']]
    dump(OUT/'delivery_validation.json',dict(verified=True,main_cases=96,tasks=72,development_cases=144,tests_passed=55,
        conditional_null_calls=v['null_calls'],prior_evidence=read(OUT/'preservation.json'),
        navigation_hashes={str(p.relative_to(ROOT)):sha256(p) for p in docs},
        report_builder_sha256=sha256(ROOT/'scripts/rp1/report_coverage_batch2.py'),
        verifier_sha256=sha256(ROOT/'scripts/rp1/verify_coverage_batch2.py'),
        pending_user_decision='D06 versus D07 priority; both real prechecks available',formal_12_method_panel_complete=False))
    print(json.dumps(dict(finalized=True,main_cases=96,development_cases=144,null_calls=v['null_calls'])))
if __name__=='__main__':main()
