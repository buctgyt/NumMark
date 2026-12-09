"""Independent scoring of saved artifacts. No embedding or extraction calls."""
from decimal import Decimal, localcontext

from .codec import parse_csv
from .storage import InputError


def score_bits(message: str, extracted: list[int | None]):
    if len(extracted) != len(message) or not message:
        raise InputError('提取结果长度必须与原始消息长度一致')
    if any(x not in (0, 1, None) for x in extracted):
        raise InputError('提取结果包含无效比特')
    errors = sum(bit is None or bit != int(truth) for truth, bit in zip(message, extracted))
    return dict(ber=errors / len(message), error_bits=errors,
                erasure_bits=sum(x is None for x in extracted), message_bits=len(message),
                definition='mismatches including erasures / original information bits', clean=True)


def measure(original: bytes, watermarked: bytes, fields: list[dict], carrier: str):
    h, before, bi = parse_csv(original)
    h2, after, ai = parse_csv(watermarked)
    if h != h2 or len(bi) != len(ai):
        raise InputError('保存回读后的表头或记录数量改变')
    rules = {f['name']: f for f in fields}
    per_column, violations = [], []
    changed_total, finite_total = 0, 0
    with localcontext() as ctx:
        ctx.prec = 240
        for j, name in enumerate(h):
            rule = rules[name]
            changed = finite = 0
            max_change = squared = Decimal(0)
            textual_changes = integer_violations = range_violations = 0
            for a, b in zip(bi, ai):
                x, y = before[a][j], after[b][j]
                if x != y:
                    textual_changes += 1
                    if name != carrier or rule['permission'] != 'allow':
                        violations.append(dict(code='field_preservation', field=name, row=a+1))
                try:
                    dx, dy = Decimal(x.strip()), Decimal(y.strip())
                    if not dx.is_finite() or not dy.is_finite():
                        continue
                except Exception:
                    continue
                finite += 1
                if ((rule.get('value_min') is not None and dy < Decimal(str(rule['value_min']))) or
                        (rule.get('value_max') is not None and dy > Decimal(str(rule['value_max'])))):
                    range_violations += 1
                # Unchanged unrelated columns may contain extreme decimal exponents.
                if x == y:
                    continue
                delta = abs(dy-dx)
                changed += int(delta != 0)
                max_change = max(max_change, delta)
                squared += delta * delta
                if rule['preserve_integer'] and dy != dy.to_integral_value():
                    integer_violations += 1
            if name == carrier and rule['preserve_integer']:
                integer_violations = sum(Decimal(after[a][j]) != Decimal(after[a][j]).to_integral_value() for a in ai)
            budget = rule['max_abs_change']
            if name == carrier and (budget is None or max_change > Decimal(str(budget))):
                violations.append(dict(code='actual_budget', field=name))
            if integer_violations:
                violations.append(dict(code='integer_preservation', field=name))
            if range_violations:
                violations.append(dict(code='value_interval',field=name,count=range_violations))
            changed_total += changed
            finite_total += finite
            per_column.append(dict(field=name, finite_cells=finite, changed_cells=changed,
                changed_ratio=changed/finite if finite else None,
                max_abs_change=float(max_change) if finite else None,
                mse=float(squared/finite) if finite else None,
                mse_unit='原始字段单位的平方', max_abs_change_unit='原始字段单位',
                textual_cells_changed=textual_changes, integer_violations=integer_violations,
                range_violations=range_violations,value_min=rule.get('value_min'),value_max=rule.get('value_max'),
                budget=budget, role=rule['role'], permission=rule['permission']))
    return dict(per_column=per_column, changed_cells=changed_total, finite_numeric_cells=finite_total,
                changed_ratio=changed_total/finite_total if finite_total else None,
                changed_ratio_denominator='原始表与回读表对应位置均为有限数值的单元数',
                constraints_passed=not violations, violations=violations[:100],
                unchanged_other_fields=not any(v['code']=='field_preservation' for v in violations),
                nrmse=None, downstream=None, scope='原始数据到保存回读后的水印数据；按字段报告，不混合不同单位的 MSE')
