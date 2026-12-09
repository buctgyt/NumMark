"""Scalar reference codecs, raw bits, one carrier per bit. No framing or CRC.

QIM uses two zero-offset lattices q*(2*k+b). This is a primitive-level
implementation, not the legacy scientific benchmark adapter. Extraction uses
only saved CSV bytes, the public extraction context and a key, never truth bits.
"""
from __future__ import annotations

import csv
import hashlib
import hmac
import io
from decimal import Decimal, ROUND_HALF_EVEN, localcontext

from .storage import InputError

PROTOCOL = 'scalar-raw-bits-v1'
MAX_OUTPUT_BYTES = 12 * 1024 * 1024


def parse_csv(raw: bytes):
    rows = list(csv.reader(io.StringIO(raw.decode('utf-8-sig'), newline=''), strict=True))
    if not rows:
        raise InputError('水印文件缺少表头')
    headers, physical = rows[0], rows[1:]
    indices = [i for i, row in enumerate(physical) if row]
    if any(len(physical[i]) != len(headers) for i in indices):
        raise InputError('水印文件的记录列数不一致')
    return headers, physical, indices


def decimal_value(value: str, *, limit=Decimal('1e12')) -> Decimal:
    try:
        d = Decimal(value.strip())
    except Exception as exc:
        raise InputError('载体含不可解析数值') from exc
    if (not d.is_finite() or len(d.as_tuple().digits) > 64 or
            d.copy_abs() > limit or d.as_tuple().exponent < -100 or
            (d and d.adjusted() < -100)):
        raise InputError('载体超出执行器数值范围：最多 64 位有效数字、绝对值不超过 1e12、小数指数不低于 -100')
    return d


def carrier_order(count: int, length: int, key: str) -> list[int]:
    if length > count or length < 1:
        raise InputError('消息位数超过可用载体数量')
    secret = key.encode('utf-8')
    return sorted(range(count), key=lambda i: (
        hmac.new(secret, b'DataMark/scalar-raw-bits-v1/row/' + i.to_bytes(8, 'big'), hashlib.sha256).digest(), i
    ))[:length]


def encode(raw: bytes, *, method: str, field: str, strength: float, message: str, key: str):
    headers, physical, indices = parse_csv(raw)
    if method not in ('QIM', 'LSB') or headers.count(field) != 1:
        raise InputError('执行器不支持该方法或载体字段')
    column = headers.index(field)
    q = Decimal(str(strength))
    if not Decimal('1e-12') <= q <= Decimal('1e6') or (method == 'LSB' and q != 1):
        raise InputError('执行器支持 QIM 参数 1e-12 至 1e6；LSB 步长固定为 1')
    values = [decimal_value(physical[i][column]) for i in indices]
    if method == 'LSB' and any(x != x.to_integral_value() for x in values):
        raise InputError('LSB 不接受非整数载体，不自动取整')
    order = carrier_order(len(indices), len(message), key)
    with localcontext() as ctx:
        ctx.prec = 180
        for pos, bit in zip(order, message):
            value = values[pos]
            if method == 'QIM':
                k = ((value / q - int(bit)) / 2).to_integral_value(rounding=ROUND_HALF_EVEN)
                output = q * (2 * k + int(bit))
            else:
                output = Decimal((int(value) & ~1) | int(bit))
            if output != value:
                physical[indices[pos]][column] = str(int(output)) if output==output.to_integral_value() else format(output, 'f')
    stream = io.StringIO(newline='')
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(headers)
    writer.writerows(physical)
    output = stream.getvalue().encode('utf-8')
    if raw.startswith(b'\xef\xbb\xbf'):
        output = b'\xef\xbb\xbf' + output
    if len(output) > MAX_OUTPUT_BYTES:
        raise InputError('保存后的 CSV 超过执行器 12 MiB 上限')
    context = dict(protocol=PROTOCOL, method=method, field=field, strength=str(q),
                   headers=headers, row_count=len(indices), message_length=len(message),
                   offset='0', carrier_rule='HMAC-SHA256 row order; first L distinct rows',
                   serialization='UTF-8 CSV; LF; exact decimal carrier values; preserve BOM if present',
                   extraction_dependencies=['watermarked CSV', 'public extraction context', 'key'],
                   coding='raw bits; one carrier per bit; no frame, CRC, ECC or repetition')
    return output, context


def extract(raw: bytes, context: dict, key: str) -> list[int | None]:
    """No original message or original data enters this function."""
    headers, physical, indices = parse_csv(raw)
    if context['protocol'] != PROTOCOL or headers != context['headers']:
        raise InputError('提取上下文或表头不匹配')
    if len(indices) != context['row_count']:
        raise InputError('当前提取器要求保存回读后的行数不变；未接入删除攻击')
    column = headers.index(context['field'])
    q = Decimal(context['strength'])
    result = []
    with localcontext() as ctx:
        ctx.prec = 180
        for pos in carrier_order(len(indices), context['message_length'], key):
            try:
                x = decimal_value(physical[indices[pos]][column],limit=Decimal('1000001000000'))
                if context['method'] == 'LSB':
                    result.append(int(x) % 2 if x == x.to_integral_value() else None)
                elif context['method'] == 'QIM':
                    unit = x / q
                    nearest = unit.to_integral_value(rounding=ROUND_HALF_EVEN)
                    result.append(None if abs(unit-nearest) == Decimal('.5') else int(nearest) % 2)
                else:
                    raise InputError('提取方法未接入')
            except InputError:
                result.append(None)
    return result
