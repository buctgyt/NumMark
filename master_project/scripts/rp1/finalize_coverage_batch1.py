"""Publish navigation and delivery manifest only after exact replay passes."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark.common import dump,sha256
OUT=ROOT/'results/rp1_coverage_batch1'
def read(p):return json.loads(Path(p).read_text())
def update(path,fn):
    p=ROOT/path;p.write_text(fn(p.read_text()))
def after_title(text,paragraph):
    title,body=text.split('\n',1)
    return title+'\n\n'+paragraph+'\n'+body
def main():
    v=read(OUT/'verification.json');assert v['verified'] and v['cases']==96 and v['tasks']==63
    groups=read(OUT/'grouped_results.json')
    status='已完成第一批覆盖扩展：2个通用数据集＋OISST、8项方法、24项校准和72项验证；63份验证成品完成用途评价，另有6项实现不兼容、3项数值失败。全部96项记录重放通过，正式全方法协议尚未冻结。'
    link='[第一批覆盖扩展报告](../results/rp1_coverage_batch1/report.md)'
    update('docs/RP1_Benchmark_Master_Plan.md',lambda s:s.replace('版本：1.3','版本：1.4').replace('已完成真实UCI＋OISST首轮试运行及UCI检测／字段约束配对实验；正式全方法协议尚未冻结。',status).replace('查5项方法包装与工程验收边界','查原5项包装与新增3项批次适配的边界'))
    update('docs/RP1_Benchmark_Master_Plan.md',lambda s:after_title(s,'最新结果：'+link+'；[协议与适配边界](RP1_Coverage_Batch1_Protocol.md)。新增Sion、WATERMILL、Shehab及Bike Sharing回归。WATERMILL检测为信用卡3/3、单车2/3、OISST3/3；Sion和Shehab当前配置均未完整恢复64位。失败与任务结果一起保留。'))
    update('docs/RP1_Benchmark_Master_Plan.md',lambda s:s.replace('**下一步按接口批量扩展：**可并行准备其余兼容表格方法的包装，以及第二个通用表格数据集的预检与无水印基线；完成数据登记后统一批跑。每个数据仍要核对语义、精度、划分、容量、任务和检测阈值，不再逐数据复制整套流程。TabularMark和TAB-DRW当前失败保留为边界证据，不以全部修复成功作为扩大覆盖的前提。EuroSAT、PDEBench仍并列候选，完成两类预检后决定顺序。',
        '**下一步依据本批缺口扩展：**优先做WATERMILL消息位覆盖、Sion消息量／预算、Shehab搜索预算／数值尺度的开发集对照，并处理TAB-DRW非有限数值；失败原配置保留。继续接入其余兼容方法，科学数据方面保留EuroSAT与PDEBench并列候选，完成两类真实预检后决定顺序。Bike Sharing本批修改的是派生特征表，若扩展到原始时间序列发布，需另加跨行滞后一致性协议。'))
    update('README.md',lambda s:s.replace('已完成“通用数据＋OISST”首轮试运行，以及UCI检测校准、字段约束适配的配对实验；下一步按数据结构批量扩展兼容方法与数据，正式全方法协议尚待冻结。',status).replace('新框架已接入5项代表方法，真实UCI＋既有OISST子集试运行包含30项配置，27份成品完成完整复算，3项HGW通用数据配置因实现限制未运行；保留检测、输入约束及预算失败。其余28项尚待接入新框架，正式全方法比较未完成。',
        '新批次入口已支持8项方法：原5项包装＋Sion、WATERMILL、Shehab；通用CLI仍保留原5项列表。第一批覆盖两个真实UCI数据集及OISST，63份验证成品、8项跨阶段不兼容及4项数值失败均保留并复算；其余25项尚待接入新批次接口。历史30项试运行和UCI v2保持原位，正式全方法比较未完成。'))
    update('README.md',lambda s:s.replace('| 明确研究目标、范围和实施顺序 |', '| 查看最新覆盖扩展与分组比较 | [本批报告](results/rp1_coverage_batch1/report.md)、[统一主表](results/rp1_coverage_batch1/grouped_comparison.csv)、[协议](docs/RP1_Coverage_Batch1_Protocol.md) |\n| 明确研究目标、范围和实施顺序 |'))
    update('docs/README.md',lambda s:s.replace('- [RP1 Benchmark总体研究与实施规划]', '- [第一批覆盖扩展](../results/rp1_coverage_batch1/report.md)：两个通用数据集＋OISST、8项方法；[协议](RP1_Coverage_Batch1_Protocol.md)、[分组主表](../results/rp1_coverage_batch1/grouped_comparison.csv)、96项记录重放。\n- [RP1 Benchmark总体研究与实施规划]',1))
    update('docs/RP1_Benchmark_Stage3_Framework.md',lambda s:after_title(s,'> 最新覆盖模块：[第一批协议](RP1_Coverage_Batch1_Protocol.md)和'+link+'。`coverage_methods.py`新增Sion／WATERMILL／Shehab，`run_coverage_batch1.py`复用数据、任务和检测模块批量运行8项方法。旧CLI和下文v0.1历史截点仍为5项，不能混同为当前全部方法状态。'))
    update('docs/RP1_Benchmark_Stage2_Candidates.md',lambda s:after_title(s,'> 最新证据：'+link+'已完成D03真实Bike Sharing预检、回归基线和8项方法组合登记；D01、D03、D04均进入本批，D02、D05、D06、D07状态仍按各自登记。D06/D07的并列候选决策不变。'))
    update('docs/RP1_Experimental_Results_Overview.md',lambda s:after_title(s.replace('结果版本1.37','结果版本1.38'),
        '**第一批覆盖扩展：**'+link+'。8项方法×3数据集×（1校准＋3验证）共96项，84份成品（21校准＋63验证）、8项HGW不兼容、4项TAB-DRW/OISST数值失败全部重放。50项相关测试通过。AK／QIM／TabularMark三个数据集均3/3检测通过；HGW仅OISST兼容且3/3；WATERMILL为3/3、2/3、3/3；Sion／Shehab本配置均0/3，TAB-DRW两个通用数据集0/3。不能把该结果替换为此前v2的同名方法结果：划分、校准重复、密钥和共同投影协议不同。'))
    update('docs/Project_Architecture.md',lambda s:after_title(s,'最新覆盖批次：新增适配器在[coverage_methods.py](../src/watermark/benchmark/coverage_methods.py)，配置在[coverage_batch1](../configs/rp1/coverage_batch1/protocol.json)，运行／报告入口为`scripts/rp1/run_coverage_batch1.py`与`report_coverage_batch1.py`。真实单车原数据在`data/raw/uci_bike_sharing_275/`，派生输入在`data/processed/benchmark/D03_bike_hourly_lags.csv`；成品、检测、任务和失败分别在`results/rp1_coverage_batch1/{calibration,validation}/数据集/方法重复/`。'+link+'提供统一主表。'))
    p=ROOT/'configs/rp1/benchmark_redesign_v1/stage2_candidates.json';j=read(p);j['version']='1.3'
    for e in j['datasets']:
        if e['id']=='D03':e.update(status='real_data_prechecked_regression_and_first_coverage_complete',prepared_data='data/processed/benchmark/D03_bike_hourly_lags.csv',evidence='results/rp1_coverage_batch1/report.md',watermark_object='materialized_lag_feature_table_not_raw_series')
        if e['id'] in ['D01','D03','D04']:e['coverage_batch1']='results/rp1_coverage_batch1/grouped_comparison.csv'
    j['next_work']='Use coverage-batch evidence for development-only capacity/budget/search controls, retain failures, expand compatible adapters. D06/D07 remain equal candidates pending both real-data prechecks.';dump(p,j)
    p=ROOT/'configs/project_layout.json';j=read(p);b=j['benchmark_framework']
    b.update(scope='first coverage batch complete on D01/D03/D04; formal full-method protocol pending',
             connected_adapters=['AK','QIM','HGW','TabularMark','TAB-DRW','Sion','WATERMILL','Shehab'],
             legacy_cli_connected_adapters=['AK','QIM','HGW','TabularMark','TAB-DRW'],remaining_registered_methods=25)
    b['coverage_batch1']=dict(entry='scripts/rp1/run_coverage_batch1.py',adapter='src/watermark/benchmark/coverage_methods.py',
          protocol='configs/rp1/coverage_batch1/protocol.json',documentation='docs/RP1_Coverage_Batch1_Protocol.md',
          report='results/rp1_coverage_batch1/report.md',verification='results/rp1_coverage_batch1/verification.json',
          configurations=96,validation_evaluated=63,datasets=['D01','D03','D04'])
    dump(p,j)
    statistical=dict(checked='11/11',scope='descriptive engineering comparison; no significance or population usability claims',items={
       'Simpson':'Results stratified by dataset and function; no pooled ranking',
       'ecological':'Grid-point days and key repetitions not promoted to independent datasets',
       'Berkson':'Bike complete-lag filtering limits sampling scope; excluded rows counted',
       'collider':'No causal regression adjustment claim; fixed task inputs',
       'base_rate':'Conditional wrong-key rate only; no real-world ownership posterior',
       'regression_to_mean':'Fixed parameters and all keys retained; no selection of extreme winners',
       'survivorship':'All96 configurations and initial calibration retained, including12 failures/incompatible',
       'look_elsewhere':'All24 dataset-method groups reported; intervals not simultaneous guarantees',
       'forking_paths':'Frozen before validation; runner-only revision archived; pilot not confirmatory',
       'correlation_causation':'Task comparisons same scoring input; no claim that budget alone explains between-method changes',
       'reverse_causality':'All Bike lag timestamps strictly precede targets; forecasting is predictive not causal'})
    dump(OUT/'interpretation_audit.json',statistical)
    files=[p for p in OUT.rglob('*') if p.is_file() and p.name not in ['manifest.json','delivery_validation.json']]
    dump(OUT/'manifest.json',{str(p.relative_to(OUT)):sha256(p) for p in sorted(files)})
    dump(OUT/'delivery_validation.json',dict(verified=True,replay=v,tests_passed=50,
        datasets=3,connected_methods=8,registered_methods=33,remaining_adapters=25,
        grouped_rows=len(groups),prior_evidence=read(OUT/'preservation.json'),
        raw_data_precheck=read(OUT/'bike_precheck_verification.json'),
        report_sha256=sha256(OUT/'report.md'),report_builder_sha256=sha256(ROOT/'scripts/rp1/report_coverage_batch1.py'),
        finalizer_sha256=sha256(Path(__file__)),formal_protocol=False,
        limitations=['engineering parameter points','conditional key intervals only','one new derived general-data task','no new scientific domain','legacy CLI not merged']))
    print(json.dumps(dict(finalized=True,cases=v['cases'],tasks=v['tasks'],null_calls=v['null_calls'])))
if __name__=='__main__':main()
