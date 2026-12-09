"""Capability metadata for planning, deliberately independent of legacy codecs."""
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parents[4]
REGISTRY_VERSION = 'numeric-preflight-v1'
METHODS = [
    dict(id='Shehab', name='Shehab · 分组统计（本地复现）', preflight_supported=True, parameter='strength',
         parameter_label='单值修改幅度', parameter_unit='所选字段的原始单位', suggested_parameters=[0.1,0.5,1],
         integer_only=False, source='SciWaterBench/shehab_v083/method.py',
         implementation_note='完整分组、约束优化和阈值提取流程；本地复现，需稳定标识列，不保持整数。',
         checks=['稳定且唯一的标识列','完整有限数值列','不要求整数保持','修改幅度不超过预算','分组容量与消息条件']),
    dict(id='QIM', name='QIM · 逐值量化', preflight_supported=True, parameter='strength',
         parameter_label='量化间隔', parameter_unit='所选字段的原始单位', suggested_parameters=[1,2,5],
         integer_only=False, source='SciWaterBench/owb/methods.py',
         implementation_note='仅复用 quantize 原语的适用条件；不沿用旧的 UTF-8 帧、CRC 或重复编码。',
         checks=['完整有限数值列','保持整数时使用整数参数','理论量化位移界不超过单值预算','载体数量必要条件']),
    dict(id='LSB', name='LSB · 整数最低位', preflight_supported=True, parameter='strength',
         parameter_label='最低位步长', parameter_unit='整数刻度', suggested_parameters=[1],
         integer_only=True, source='src/watermark/system/web/lsb_text.py',
         implementation_note='整数最低位替换原语；不是 AK 存在性检测方法，不沿用旧消息帧。',
         checks=['完整有限整数列','保持整数','步长固定为 1','单值预算至少为 1','载体数量必要条件']),
    dict(id='HGW', name='HGW', preflight_supported=False, parameter='strength',
         parameter_label='占位参数', parameter_unit='尚未登记', suggested_parameters=[1],integer_only=False,
         source='reports/rp1_common_protection_comparison_v4/可比条件与无攻击审查.csv',
         implementation_note='有历史研究结果；任意新 CSV 的约束检查接口尚未接入。',checks=[]),
    dict(id='WATERMILL', name='WATERMILL', preflight_supported=False, parameter='strength',
         parameter_label='占位参数', parameter_unit='尚未登记', suggested_parameters=[1],integer_only=False,
         source='reports/rp1_common_protection_comparison_v4/可比条件与无攻击审查.csv',
         implementation_note='有历史研究结果；任意新 CSV 的约束检查接口尚未接入。',checks=[]),
]


def catalog():
    sources=[]
    for relative in sorted({m['source'] for m in METHODS} | {
        'configs/rp1/metric_test_rules_v4_1.json',
        'configs/rp1/task_metric_registry_v4_2.json',
        'src/watermark/system/console_api/catalog.py',
        'src/watermark/system/console_api/planning.py',
        'src/watermark/system/console_api/schemas.py',
        'src/watermark/system/console_api/storage.py',
    }):
        p=ROOT/relative
        sources.append(dict(path=relative,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    return dict(version=REGISTRY_VERSION,methods=METHODS,sources=sources,
                execution_enabled=True,execution_protocol='scalar-raw-bits-v1',notes=[
                    '候选通过仅指当前数据、字段和参数的前置检查，不代表 BER 或用途达标。',
                    '消息长度检查是逐值载体数量的必要条件，不是有效消息容量测量。',
                    '按字段分别生成配置，不合并不同字段的数值单位或容量。',
                    '执行接口接入 QIM 零偏移逐值量化与整数 LSB；原始消息位逐值嵌入，不调用旧消息帧。',
                    '保护与用途分别登记测量；支持固定回归任务，未测指标不计为通过。',
                ])
