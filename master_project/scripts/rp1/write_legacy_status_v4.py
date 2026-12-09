"""Write a new navigation entry after full v4 completion; old sealed docs stay fixed."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/rp1_legacy_uniform_v4'
s=json.loads((OUT/'summary.json').read_text());review=json.loads((OUT/'review/summary.json').read_text())
assert s['registered_combinations']==126 and s['current_registered_combinations']==306
assert s['status_counts'].get('pending',0)==0 and s['status_counts'].get('execution_error',0)==0
assert review['audit_pass']
complete=s['status_counts'].get('complete',0);inc=s['status_counts'].get('incompatible',0)
current=s['current_status_counts'];n=s['validation_records'];passed=s['detection_pass']
p=ROOT/'docs/RP1_Current_Research_Status_v4.md'
p.write_text(f'''# RP1 当前研究进度与实施入口 v4

日期：2026-10-23。本页为新批次研究入口；旧总体规划、v2/v3报告及其文件校验清单保持原版本，避免历史证据随导航更新失效。

**当前覆盖：18项数值方法×17个独立数据源，共306个组合登记；{current.get('complete',0)}个完成、{current.get('incompatible',0)}个在当前适配及参数条件下结构或容量不兼容。** 旧180行与本批126行逐行保留版本身份。统一接口与对照流程已覆盖17来源，v2/v3/v4表示和允许修改范围仍有登记差异，不能把全表当作相同全部条件的总排名。

## 本批交付

历史7个来源：信用卡违约、单车租赁、OISST日尺度、PDEBench、葡萄酒质量、家庭用电、北京空气质量。本批126组合中{complete}完整、{inc}不兼容，{n}份正式验证中{passed}份通过检测检查。每个完整组合保留1次开发、3次校准、3次验证；检测失败也保留任务与数值结果。主表同时登记消息量、Original、辅助信息、预算、字段约束和实际修改比例。

- [本批报告与任务变化](../results/rp1_legacy_uniform_v4/report.md)
- [306组合当前主表](../results/rp1_legacy_uniform_v4/current_main_table.csv)
- [126组合本批主表](../results/rp1_legacy_uniform_v4/main_table.csv)
- [原始/表示/水印任务对照](../results/rp1_legacy_uniform_v4/task_comparison.csv)
- [独立复核](../results/rp1_legacy_uniform_v4/review/report.md)
- [冻结协议](RP1_Legacy_Uniform_Protocol_v4.md)

## 表示与真实结构

新有界定点表示在合法整数tick集合内构造干净控制与水印投影。真实D16的8处湿度上界违规在新干净控制中消除，其他值不变，保存回读及整数检查通过；这是控制回归，不重写D16旧检测或任务结果。

D03是六滞后特征表，不能冒充原始连续序列发布；D09/D10使用全部原始阶段行和精确lag评分映射，实体和缺失小时边界保留。OISST保留单SST字段、MHW/DHW事件评价；PDEBench保持真实时间轴与共同未观测位置上的固定POD评分，限既有16轨迹、64×64采样网格。标签、目标、类别、ID和坐标均保护。

D04/SDHSW原通用字段矩阵接口产生的一次异常完整保留；进一步核对发现原核心需要格点×时间矩阵，因此另实现真实时间维度映射v4b，重新完成开发、校准与验证。主表明确采用新适配并引用旧失败，不合并重复，也不把原异常称为检测失败。其他未解决异常均阻断完整交付。

## 结论与下一步

当前证据覆盖检测有效性、数值/结构诊断及固定用途任务；检测通过与用途适用性分开。1%训练标准差只是共同工程预算，不能替代领域用途容差。科学事件变化和基础预测分数按各自单位解释，不混合为单一科学质量分数。本批没有攻击鲁棒性或水印训练数据重新训练结论。

下一阶段优先用已形成的矩阵选择代表方法和数据开展参数权衡及常见数据处理条件验证；围绕检测失败、科学状态变化和任务下降的具体证据缺口安排，避免所有组合盲目加倍重复。其余数值方法按核心机制、结构与操作协议接入，生成与注册类使用独立协议。
''')
print(str(p))
