"""Update current entry points after verified publication, preserving history."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/rp1_image_payload_v1'


def main():
    summary=json.loads((OUT/'summary.json').read_text())
    verification=json.loads((OUT/'verification.json').read_text())
    assert verification['status']=='verified' and summary['new_validation_records']==72
    marker='image-payload-numeric-v1'
    names=['CURRENT.md','docs/RP1_Benchmark_Overview_Current.md','docs/RP1_Benchmark_Master_Plan.md',
           'docs/RP1_Evaluation_Design_v1.md','docs/RP1_Applicability_Conditions_Current.md',
           'docs/Project_Architecture_Current_v6.md']
    for name in names:
        p=ROOT/name;body=p.read_text();prefix='' if name=='CURRENT.md' else '../'
        module='docs/RP1_Experiment_Modules_Current.md' if name=='CURRENT.md' else 'RP1_Experiment_Modules_Current.md'
        block=f'''<!-- {marker} -->
**当前入口：三个实验模块已明确；8项候选完成范围与机制去重审查，优先三项完成首轮分组比较。**

实验按“方法综合比较、用途影响分析、适用条件验证”组织，具体指标和对照见[当前实验模块]({module})，不要求显式RQ编号。

新增3个数值适配版本×8数据集＝24配置，168份开发/校准/验证成品，其中72份正式验证；复用8组Li2005历史对照，形成32行分组主表。{summary['detection_all3']}/24配置三次均通过本轮条件检测检查，{summary['complete_message_all3']}/24配置三次均完整恢复消息；任务变化单列，不直接判定普遍可用性。

身份和计数分开：**Gort2017按作者机制适配纳入正式范围；Zhang2011、ATBaM原文关键细节尚待核实，以声明的实验配置单列。** 当前27项直接方法＋5项零水印，21数据源；正式直接矩阵567＝430已评价＋124不兼容＋13未评价。两项待原文确认配置的16个已评价组合另计，不用它们增加正式独立方法数量。

[完整报告]({prefix}reports/rp1_image_payload_v1/report.md) · [32行分组主表]({prefix}reports/rp1_image_payload_v1/grouped_comparison.csv) · [8项机制核查]({prefix}reports/rp1_image_payload_v1/candidate_mechanism_audit.md) · [672行正式覆盖索引]({prefix}reports/rp1_image_payload_v1/current_formal_index.csv) · [16行实验配置]({prefix}reports/rp1_image_payload_v1/provisional_profile_comparison.csv) · [当前方法范围v5]({prefix}configs/rp1/numerical_scope_v5/method_scope.json)

旧651行全部测量/判定/补充模型/独立数据/训练用途字段逐单元保留。新Gort行提供基础比较证据，未声称具备旧方法的全部扩展验证或容差分析。当前下一步缺口见本轮报告；历史“无未评价项”只对应原26项方法。

实现位于`src/watermark/benchmark/image_payload_v1.py`；执行入口为`scripts/rp1/image_payload_v1_execute.py`；协议、成品、报告分别位于`configs/rp1/image_payload_v1/`、`results/rp1_image_payload_v1/`、`reports/rp1_image_payload_v1/`。一般水印鲁棒性仍只在Hydraulic，零水印不新增鲁棒性。
<!-- /{marker} -->
'''
        opening=f'<!-- {marker} -->';closing=f'<!-- /{marker} -->'
        if opening in body:
            before,tail=body.split(opening,1);_,after=tail.split(closing,1);body=before+after.lstrip('\n')
        head,sep,tail=body.partition('\n')
        p.write_text(head+'\n\n'+block+'\n'+tail.lstrip('\n'))
    print('CURRENT_ENTRIES_UPDATED',len(names))


if __name__=='__main__':main()
