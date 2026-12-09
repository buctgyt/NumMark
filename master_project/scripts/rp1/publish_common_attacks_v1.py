"""Publish only after all prespecified executable jobs and checks complete."""
from pathlib import Path
import sys,csv,collections,json
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import report_common_attacks_v1 as report,verify_common_attacks_v1 as verify

def main():
    state=report.main(workbook=True);assert state['status']=='complete'
    verify.main();audit=report.c.msg.A.read(report.OUT/'verification.json');assert audit['status']=='passed'
    rows=report.csvrows(report.OUT/'当前逐配置清单.csv');panel=[r for r in rows if r['本轮范围']=='是']
    counts=collections.Counter(r['当前状态'] for r in panel);assert not counts['缺失']
    summary=report.csvrows(report.OUT/'当前数据集汇总.csv')
    total=report.csvrows(report.OUT/'共同攻击与用途结果.csv');observations=sum(int(r['观测数']) for r in total)
    new=state['newly_completed_observations'];negative=audit['counts']['presence_observations']+audit['counts']['zero_observations']
    p=ROOT/'docs/RP1_Common_Attacks.md';s=p.read_text()
    s=s.replace('覆盖清单已完成，主实验正在执行。','覆盖清单和本轮全部可执行主实验均已完成并核查。')
    insertion=f'''本轮完成情况：46个消息配置、45个存在性检测配置、162份零水印证书全部完成或复用。新增{new:,}条攻击记录，另有{negative:,}次错误密钥核验。与既有Forest结果合并后，共{len(total):,}个“配置／输入／攻击／强度”条件、{observations:,}条攻击记录。完成表示记录齐全，不表示保护效果达标。

本轮143个配置编号对应715个“配置＋攻击类型”项目，其中**{counts['已有']}项已有、0项缺失、{counts['不支持']}项不支持**。全22个数据集清单中保留的其他缺项，包含本轮范围外的方法和历史搜索参数，并不表示必须全部补做。

下表每个单元格依次为“已有／缺失／不支持”的配置数；不同注册输入仍在结果表中分开。

| 数据集 | 删除 | 更新 | 替换 | 置零 | 混合 |
|---|---:|---:|---:|---:|---:|
'''
    for did in report.c.inventory.DATASETS:
        rr=[r for r in summary if r['数据集']==did];by={r['攻击']:r for r in rr}
        cells=['／'.join(by[a][k] for k in ('本轮配置已有','本轮配置缺失','本轮配置不支持')) for a in ('删除','更新','替换','置零','混合')]
        insertion+='| '+rr[0]['名称']+' | '+' | '.join(cells)+' |\n'
    marker='<!-- main-attack-completion -->'
    if marker not in s:s=s.replace('## 2. 统一的攻击条件',marker+'\n\n'+insertion+'\n[最终核查记录](../reports/rp1_common_attacks_v1/verification.json)。\n\n<!-- /main-attack-completion -->\n\n## 2. 统一的攻击条件')
    s=s.replace('计算仅缓存QIM的原生密钥映射、AK的原生HMAC选位结果；同规模、同密钥的QIM解码结果和AK代表攻击分数会与原实现核对，不改变水印算法。',
        '执行时复用了QIM密钥映射、AK选位、B2Mark分组和TabularMark分区，并批量计算SDHSW互不重叠的直方图区间。各项优化均与原实现核对：QIM解码结果、存在性检测分数，以及SDHSW的逐位输出、投票矩阵和完整恢复数组一致。原参数、攻击、阈值和重复次数不变；等价性记录见执行目录。')
    p.write_text(s)
    p=ROOT/'docs/RP1_Extension_Results_Analysis.md';s=p.read_text()
    s=s.replace('当前先补齐9个数据集的五类共同攻击，噪声对照暂缓。','最近9个数据集既有比较配置的五类共同攻击已补齐可执行缺项，噪声对照暂缓。')
    s=s.replace('当前优先执行五类共同攻击。','五类共同攻击的可执行主实验现已完成。')
    s=s.replace('当前优先补齐共同攻击条件下的比较，再结合用途指标给出方法与参数的选择依据。','五类共同攻击的可执行结果已补齐，并与用途指标关联，可用于比较方法与参数的取舍。')
    p.write_text(s)
    p=ROOT/'docs/RP1_Robustness_Protocol_Literature_Audit.md';s=p.read_text().replace('先补齐最近9个数据集。','最近9个数据集既有比较配置的可执行主实验已完成。');p.write_text(s)
    for name in ['CURRENT.md','docs/README.md']:
        p=ROOT/name;s=p.read_text().replace('主实验执行中，随机噪声对照暂缓。','全部可执行主实验已完成并核查，随机噪声对照暂缓。');p.write_text(s)
    for name in ['RP1_Protection_Utility_Results_Master.md','RP1_Systematic_Results_Analysis.md','RP1_Common_Protection_Comparison.md']:
        p=ROOT/'docs'/name;s=p.read_text().replace('当前正在补齐最近9个数据集的主实验。','最近9个数据集既有比较配置的可执行主实验已全部补齐并核查。');p.write_text(s)
    p=ROOT/'docs/RP1_Required_Experiments.md';s=p.read_text().replace('当前优先补齐最近9个数据集的五类共同攻击，先列覆盖清单，再补可执行缺项；随机幅度噪声对照暂缓。','最近9个数据集既有比较配置的五类共同攻击已完成：本轮范围内621项已有、0项缺失、94项不支持；随机幅度噪声对照暂缓。')
    if '| 五类共同攻击主实验 |' not in s:
        s=s.replace('| OISST旧结果合并 |',f'| 五类共同攻击主实验 | 已完成 | 最近9个数据集既有比较配置；新增{new:,}条攻击记录、{negative:,}次错误密钥核验；本轮可执行缺项为0 |\n| OISST旧结果合并 |',1)
    p.write_text(s)
    # A BC optimization was checked but not used by the main run; distinguish
    # that diagnostic from the two equivalence addenda actually applied.
    bc=ROOT/'configs/rp1/common_attacks_v1/bc_cache_addendum.json'
    if bc.exists() and not (report.c.OUT/'run-bc-cached.json').exists():
        a=report.c.msg.A.read(bc);a['status']='validated_not_used_for_main_run';report.c.write(bc,a)
    report.c.write(report.OUT/'delivery_verification.json',dict(status='passed',completed_jobs=253,panel_status=dict(counts),all_conditions=len(total),all_attack_records=observations,
        new_attack_records=new,wrong_key_records=negative,noise_experiment_started=False,overall_ranking_created=False,
        current_documents_updated=True,verification='verification.json'))
    print('PUBLISHED',len(total),observations,dict(counts),flush=True)

if __name__=='__main__':main()
