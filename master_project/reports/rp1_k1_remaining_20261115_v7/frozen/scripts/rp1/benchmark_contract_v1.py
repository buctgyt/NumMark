"""Current benchmark admission, native information-bit scoring and budgets.

Historical runners are reproduction sources, not current admission authorities.
No decoder in this module receives the expected message.
"""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / 'configs/rp1/benchmark_registry_v1.json'
CLAIMS = ROOT / 'reports/rp1_execution_claims_v1'


def registry():
    return json.loads(REGISTRY.read_text())


def entry(method):
    for row in registry()['methods']:
        if method == row['id'] or method in row.get('aliases', []):
            return row
    raise ValueError(f'算法未登记，禁止执行：{method}')


def require_admission(method, dataset, stage):
    row = entry(method)
    if row['status'] != 'admitted':
        raise ValueError(f'{method} 不准入 benchmark：{row["reason"]}')
    if method != row['id']:
        raise ValueError('执行必须使用已登记的具体实现版本')
    if dataset not in row['datasets'] or stage not in row['stages']:
        raise ValueError('算法未通过该数据集或水印作用阶段的准入')
    for path, digest in row['approved_source_sha256'].items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest() != digest:
            raise ValueError(f'已准入实现的源码已改变，须重新登记版本：{path}')
    return row


def native_information_bits(method, result, information_bits):
    """Select an explicitly reviewed final output, never guess a fallback key."""
    contract = entry(method).get('native_output')
    if not contract or not contract.get('reviewed'):
        raise ValueError(f'{method} 的原生最终输出尚未核验')
    field = contract['field']
    if field not in result:
        raise ValueError(f'缺少原生最终输出 {field}；禁止回退到其他字段或已有 BER')
    bits = np.asarray(result[field])
    if bits.shape != (information_bits,) or not np.isin(bits, [-1, 0, 1]).all():
        raise ValueError('最终信息位必须逐位对齐，且仅包含 0、1 或擦除标记 -1')
    return bits.astype(np.int8, copy=True)


def score_information_bits(bits, payload):
    expected = np.unpackbits(np.frombuffer(payload, np.uint8))
    actual = np.asarray(bits)
    if not len(expected) or actual.shape != expected.shape or not np.isin(actual, [-1, 0, 1]).all():
        raise ValueError('原始消息和最终信息位必须非空、等长且可逐位对齐')
    errors = int(np.count_nonzero(actual != expected))
    return dict(errors=errors, information_bits=len(expected), ber=errors/len(expected),
                erasures_counted_as_errors=int(np.count_nonzero(actual == -1)),
                extracted_bits=actual.tolist())


def extract_k1(method, received, ids, columns, key, quantum, context):
    """Extraction gets public dependencies only; truth is passed to scoring later."""
    if method == 'QIM-grouped64-v2':
        from k1_qim_grouped_v2 import qim_extract
        bits = qim_extract(received, ids, columns, key, quantum, context)
    elif method == 'Li-T-lattice64':
        from k1_watermark_adapter import li_extract
        bits = li_extract(received, ids, key, quantum)
    elif method in ('ATBaM-lattice64-v1', 'Li2005-lattice64-v1'):
        from k1_message_extensions_v1 import extract
        return native_information_bits(method, extract(method,received,ids,key,quantum),64)
    else:
        raise ValueError('该实现未接入当前 K1 提取接口')
    return native_information_bits(method, {'bits': bits}, 64)


def budget_metrics(original, saved, training_sd, mutable, alpha, nrmse_budget):
    x, y, sd = np.asarray(original), np.asarray(saved), np.asarray(training_sd)
    if x.ndim != 2 or y.shape != x.shape or not len(x) or sd.shape != (x.shape[1],):
        raise ValueError('预算输入形状不匹配')
    if not all(np.isfinite(v).all() for v in (x, y, sd)) or np.any(sd < 0):
        raise ValueError('预算输入必须为有限值，标准差不能为负')
    if not np.isfinite(alpha) or not np.isfinite(nrmse_budget) or min(alpha, nrmse_budget) < 0:
        raise ValueError('预算必须为非负有限数')
    if len(set(mutable)) != len(mutable) or any(j < 0 or j >= x.shape[1] for j in mutable):
        raise ValueError('候选字段重复或越界')
    varying = sd > 0
    if not varying.any():
        raise ValueError('全部字段为常量，NRMSE 无定义')
    delta = y - x
    mse = np.mean(delta**2, axis=0)
    nrmse = float(np.sqrt(np.mean(mse[varying]/sd[varying]**2)))
    immutable = sorted(set(range(x.shape[1])) - set(mutable))
    unchanged = np.array_equal(x[:, immutable], y[:, immutable]) and np.array_equal(x[:, ~varying], y[:, ~varying])
    tolerance = 32*np.finfo(float).eps*np.maximum(1, np.maximum(abs(x), abs(y)))
    cell_pass = bool(np.all(abs(delta) <= alpha*sd+tolerance))
    # Propagate only the declared floating-point tolerance to the NRMSE test.
    numeric_slack = float(np.sqrt(np.mean((tolerance[:, varying]/sd[varying])**2)))
    nrmse_pass = nrmse <= nrmse_budget+numeric_slack
    return dict(nrmse=nrmse, nrmse_budget=float(nrmse_budget), mse_by_field=mse.tolist(),
                nrmse_fields=int(varying.sum()), constant_fields_unchanged=bool(np.array_equal(x[:, ~varying], y[:, ~varying])),
                per_cell_budget_pass=cell_pass, nrmse_budget_pass=bool(nrmse_pass),
                immutable_fields_unchanged=bool(unchanged), budget_pass=bool(cell_pass and nrmse_pass and unchanged),
                derived_upper_bound=float(alpha*np.sqrt(sum(bool(varying[j]) for j in mutable)/varying.sum())),
                derived_bound_role='逐单元约束推导的理论上界，不是实测 NRMSE 或事前登记证明')


def validate_plan(config):
    if config.get('repeats') != 1 or config.get('extra_ecc_crc') is not False:
        raise ValueError('必须单条件一次，禁止项目附加 ECC/CRC')
    if config.get('attack') != '无攻击；不开展容量、保留比例或攻击实验':
        raise ValueError('当前入口仅登记无攻击用途实验')
    if not config.get('message') or not config.get('key') or config.get('seed') != 20261114:
        raise ValueError('当前 K1 版本必须使用已冻结的消息、密钥和种子')
    source = json.loads((ROOT/'configs/rp1/k1_qim_grouped_v2.json').read_text())
    for field in ('message', 'key', 'datasets', 'original_results', 'stages'):
        if config.get(field) != source[field]:
            raise ValueError(f'当前任务接口尚未登记该配置变更：{field}')
    if not config.get('methods') or not config.get('budget_sd_fractions'):
        raise ValueError('执行计划不能为空')
    if len(config['methods']) != len(set(config['methods'])) or len(config['budget_sd_fractions']) != len(set(config['budget_sd_fractions'])):
        raise ValueError('禁止重复实验条件')
    for method in config['methods']:
        for dataset in config['datasets']:
            for stage in config['stages']:
                require_admission(method, dataset, stage)
    for alpha in config['budget_sd_fractions']:
        bound = config.get('nrmse_budget_by_alpha', {}).get(str(alpha))
        if bound is None or not np.isfinite(bound) or bound < 0 or not np.isfinite(alpha) or alpha < 0:
            raise ValueError('每个强度必须显式登记有限的 NRMSE 预算 B')
    return config


def verify_files(manifest):
    for path, digest in manifest['input_sha256'].items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest() != digest:
            raise ValueError(f'已冻结输入发生变化：{path}')


def existing_condition(dataset, method, alpha, stage):
    """Find immutable completed/started conditions across output versions."""
    folder = f'{dataset}/{method}/a{alpha:g}/{stage}'
    for batch in registry()['completed_batches']:
        if method not in batch['methods']:
            continue
        output = ROOT/batch['output']
        path = output/folder
        if (path/'started.json').exists():
            verify_files(json.loads((output/'run_manifest.json').read_text()))
            return path
    return None


def claim_condition(dataset, method, alpha, stage):
    """One atomic claim across output folders; interruptions never auto-retry."""
    identity = dict(dataset=dataset, method=method, alpha=float(alpha), stage=stage,
                    credentials='K1-utility-20261114', attack='none')
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    CLAIMS.mkdir(parents=True, exist_ok=True)
    with (CLAIMS/(digest+'.json')).open('x') as handle:
        json.dump(identity, handle, ensure_ascii=False)
