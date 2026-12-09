"""Use constraints over frozen evidence; no ranking, training or watermark mutation."""
from __future__ import annotations

import copy
import hashlib
import json
import math

from .service import InputError

PROTOCOL = "use-constraints-v1"
STATES = {"retained": "符合当前要求", "excluded": "超出当前要求", "insufficient": "证据不足"}
NOTES = [
    "仅对已保存的配置和评价范围作条件筛选；没有设置限制的指标不参与判断。保留全部符合要求的配置，不合成总分、不强制选出唯一最优。",
    "不同严格比较组保留各自输入、消息长度和辅助信息条件；跨组通过同一阈值不表示算法优劣。",
    "观测最大值只覆盖已有重复；均值和最大值均不是新数据的保证，也不是置信上界。",
    "被修改记录由各配置决定，局部指标用于检查影响集中程度，不能据此作同样本算法排名。",
]


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def finite(value):
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def metric(label, unit, values=(), expected=3, scope="full", **extra):
    values = [float(x) for x in values if finite(x)]
    return dict(label=label, unit=unit, mean=sum(values) / len(values) if values else None,
                min=min(values) if values else None, max=max(values) if values else None,
                n=len(values), expected=expected, scope=scope, statistic="mean", **extra)


def catalog(evidence):
    datasets = []
    for ds in sorted({c["dataset"] for c in evidence["candidates"]}):
        rows = [c for c in evidence["candidates"] if c["dataset"] == ds]
        metrics = {}
        for c in rows:
            for key, m in c["metrics"].items():
                metrics.setdefault(key, {k: m[k] for k in ("label", "unit", "scope", "statistic")})
        datasets.append(dict(id=ds, name=rows[0]["dataset_name"], count=len(rows),
                             groups=sorted({c["group"] for c in rows}),
                             group_details=[dict(id=g,count=sum(c['group']==g for c in rows),
                                 input_rows=sorted({c.get('input_rows',0) for c in rows if c['group']==g}),
                                 message_bits=sorted({c.get('message_bits',0) for c in rows if c['group']==g}))
                                 for g in sorted({c['group'] for c in rows})],
                             fields=sorted(set(f for c in rows for f in c["known_fields"])),
                             metrics=metrics))
    return dict(protocol=PROTOCOL, datasets=datasets, notes=NOTES + evidence.get("notes", []),
                evidence_sha256=sha(evidence), source=evidence["source"])


def validate(request, evidence):
    if not isinstance(request, dict):
        raise InputError("筛选要求必须为对象")
    allowed = {"dataset", "group", "constraints", "protected_fields", "original_available", "summary_mode", "minimum_message_bits"}
    if set(request) - allowed:
        raise InputError("存在未知筛选要求")
    ds = request.get("dataset")
    datasets = {d["id"]: d for d in catalog(evidence)["datasets"]}
    if not isinstance(ds, str) or ds not in datasets:
        raise InputError("请选择已有证据的数据集")
    d = datasets[ds]
    group = request.get("group", "")
    if not isinstance(group, str) or (group and group not in d["groups"]):
        raise InputError("严格比较组不存在")
    mode = request.get("summary_mode", "mean")
    if mode not in ("mean", "observed_max"):
        raise InputError("汇总方式无效")
    original = request.get("original_available", True)
    if not isinstance(original, bool):
        raise InputError("原始数据可用性应为布尔值")
    bits = request.get("minimum_message_bits", 0)
    if type(bits) is not int or not 0 <= bits <= 1000000:
        raise InputError("消息长度要求需为 0–1000000 的整数")
    protected = request.get("protected_fields", [])
    if not isinstance(protected, list) or len(protected) > 5000 or any(not isinstance(f, str) or f not in d["fields"] for f in protected):
        raise InputError("保护字段必须来自当前证据中的已知字段")
    constraints = request.get("constraints", [])
    if not isinstance(constraints, list) or len(constraints) > 100:
        raise InputError("最多设置 100 项指标限制")
    seen = set()
    for c in constraints:
        if not isinstance(c, dict) or set(c) != {"metric", "limit"} or not isinstance(c["metric"], str) or c["metric"] not in d["metrics"]:
            raise InputError("指标不属于当前数据集的证据目录")
        if c["metric"] in seen or not finite(c["limit"]) or c["limit"] < 0:
            raise InputError("指标不可重复；上限需为有限的非负数")
        if c["metric"].endswith("ber") and c["limit"] > 1:
            raise InputError("BER 上限应在 0–1 之间")
        seen.add(c["metric"])
    return dict(dataset=ds, group=group, constraints=copy.deepcopy(constraints),
                protected_fields=sorted(set(protected)), original_available=original,
                minimum_message_bits=bits, summary_mode=mode)


def evaluate(evidence, request):
    request = validate(request, evidence)
    rows = [c for c in evidence["candidates"] if c["dataset"] == request["dataset"] and
            (not request["group"] or c["group"] == request["group"])]
    results = []
    labels = next(d["metrics"] for d in catalog(evidence)["datasets"] if d["id"] == request["dataset"])
    for candidate in rows:
        checks = []
        for limit in request["constraints"]:
            key = limit["metric"]
            m = candidate["metrics"].get(key)
            value = m.get("max" if request["summary_mode"] == "observed_max" else "mean") if m else None
            complete = bool(m and m["n"] == m["expected"] and m["expected"] > 0 and finite(value))
            # Relative tolerance is deliberately not used: thresholds retain their physical units.
            status = "unknown" if not complete else ("pass" if value <= limit["limit"] + 1e-12 else "fail")
            reason = ("缺少完整证据，未按零处理" if not complete else
                      f"{value:.8g} ≤ {limit['limit']:.8g}" if status == "pass" else
                      f"{value:.8g} > {limit['limit']:.8g}")
            checks.append(dict(metric=key, label=labels[key]["label"], unit=labels[key]["unit"],
                               status=status, value=value, limit=limit["limit"], reason=reason, evidence=m))
        for field in request["protected_fields"]:
            known = field in candidate["known_fields"] and candidate.get("fields_complete", False)
            touched = field in candidate["modified_fields"]
            status = "fail" if touched else "pass" if known else "unknown"
            checks.append(dict(metric="field:" + field, label="保护字段 · " + field, status=status,
                               reason="保存产物中已修改该字段" if touched else "保存产物中未修改该字段" if known else "缺少该字段的完整改动证据"))
        if not request["original_available"]:
            required = candidate.get("original_required")
            checks.append(dict(metric="original", label="接收端不持有原始数据", status="unknown" if required is None else "fail" if required else "pass",
                               reason="该配置需要原始数据" if required else "该配置不需要原始数据" if required is False else "未记录接收条件"))
        if request["minimum_message_bits"]:
            bits = candidate.get("message_bits")
            checks.append(dict(metric="message_bits", label="已验证的消息位数下限", value=bits, limit=request["minimum_message_bits"],
                               status="unknown" if bits is None else "pass" if bits >= request["minimum_message_bits"] else "fail",
                               reason=f"当前配置已验证 {bits} bit；不推断未测试容量"))
        status = "excluded" if any(c["status"] == "fail" for c in checks) else "insufficient" if any(c["status"] == "unknown" for c in checks) else "retained"
        results.append(dict(candidate=candidate, status=status, checks=checks))
    counts = {s: sum(r["status"] == s for r in results) for s in STATES}
    return dict(protocol=PROTOCOL, request=request, evidence_sha256=sha(evidence), source=evidence["source"],
                counts=counts, candidate_count=len(results), group_count=len({r["candidate"]["group"] for r in results}),
                constrained=bool(request["constraints"] or request["protected_fields"] or not request["original_available"] or request["minimum_message_bits"]),
                results=results, notes=NOTES + evidence.get("notes", []))
