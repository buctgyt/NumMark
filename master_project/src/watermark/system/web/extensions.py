"""Explicit adapter registry for scalar numeric methods and numeric holdout tasks.

Register trusted Python adapters here; no user-provided code is loaded.
The shared UTF-8 framing, file persistence and BER comparison belong to the runner.
"""
from dataclasses import dataclass
from typing import Protocol

from . import classification_task, regression_task, qim_text, tabular_qim, lsb_text
from .service import InputError


class WatermarkAdapter(Protocol):
    def catalog(self) -> dict: ...
    def validate(self, field: dict, strength: float, integer: bool) -> None: ...
    def codec(self, config: dict): ...
    def numeric_protocol(self, integer: bool) -> str: ...
    def capacity(self, cells: int, repetition: int) -> int: ...


class QIMAdapter:
    def catalog(self):
        return {"id": "QIM", "name": "QIM · 量化索引调制", "integer_only": False, "fixed_strength": None,
                "description": "数值／整数载体；步长决定量化格点间隔与扰动幅度。"}

    def validate(self, field, strength, integer):
        if integer and (field["kind"] != "integer" or strength != int(strength)):
            raise InputError("保持整数时，请选择整数列并使用整数步长")

    def codec(self, config):
        return tabular_qim.IntegerQIM(config["strength"]) if config["preserve_integer"] else qim_text.TextQIM()

    def numeric_protocol(self, integer):
        return "integer-lattice-v1" if integer else "float-qim-v2"

    def capacity(self, cells, repetition):
        return qim_text.capacity(cells, repetition)


class LSBAdapter(QIMAdapter):
    def catalog(self):
        return {"id": "LSB", "name": "LSB · 整数最低位替换", "integer_only": True, "fixed_strength": 1,
                "description": "仅整数列，固定修改最低位；单值改变量不超过 1。适合作为低扰动基线。"}

    def validate(self, field, strength, integer):
        if field["kind"] != "integer" or not integer or strength != 1:
            raise InputError("LSB 仅支持保持整数的整数列，嵌入步长固定为 1")

    def codec(self, config):
        return lsb_text.IntegerLSB()

    def numeric_protocol(self, integer):
        return "integer-lsb-v1"


@dataclass(frozen=True)
class TaskAdapter:
    id: str
    name: str
    kind: str
    module: object
    metrics: tuple
    artifacts: tuple = ("model.npz", "train_rows.npy", "test_rows.npy", "split.json", "predictions.csv")

    def catalog(self):
        return {"id": self.id, "name": self.name, "kind": self.kind,
                "configuration": "numeric_holdout" if self.module else "none", "metrics": list(self.metrics)}

    def validate(self, info, spec):
        if not isinstance(spec, dict):
            raise InputError("下游任务配置无效")
        if self.module:
            return self.module.validate(info, spec)
        if set(spec) != {"id"}:
            raise InputError("未配置任务时不应传入任务参数")
        return {"id": self.id}

    def evaluate(self, *args, **kwargs):
        return self.module.evaluate(*args, **kwargs)


def metric(id, name, unit="fraction", higher_is_better=True):
    return {"id": id, "name": name, "unit": unit, "higher_is_better": higher_is_better}


METHODS: dict[str, WatermarkAdapter] = {"QIM": QIMAdapter(), "LSB": LSBAdapter()}
TASKS = {
    "none": TaskAdapter("none", "仅嵌入与提取水印", "none", None, (), ()),
    classification_task.TASK_ID: TaskAdapter(classification_task.TASK_ID, "分类 · 独立测试集对照", "classification",
        classification_task, (metric("accuracy", "Accuracy"), metric("macro_f1", "Macro-F1"), metric("auroc", "AUROC"))),
    regression_task.TASK_ID: TaskAdapter(regression_task.TASK_ID, "回归 · 独立测试集对照", "regression", regression_task,
        (metric("mae", "MAE", "target_units", False), metric("rmse", "RMSE", "target_units", False), metric("r2", "R²", "dimensionless"))),
}


def method(name="QIM"):
    if not isinstance(name, str) or name not in METHODS:
        raise InputError("水印方法未登记")
    return METHODS[name]


def task(spec):
    if not isinstance(spec, dict) or not isinstance(spec.get("id"), str) or spec["id"] not in TASKS:
        raise InputError("下游任务未登记")
    return TASKS[spec["id"]]


def code_sources():
    import inspect
    modules = [__file__, qim_text.__file__, tabular_qim.__file__, lsb_text.__file__]
    modules += [inspect.getfile(type(m)) for m in METHODS.values()]
    modules += [t.module.__file__ for t in TASKS.values() if t.module]
    return sorted(set(modules))
