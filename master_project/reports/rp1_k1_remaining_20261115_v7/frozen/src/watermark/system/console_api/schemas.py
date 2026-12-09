from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, BeforeValidator, model_validator


def finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('请输入有限数值，不接受布尔值、NaN 或 Infinity')
    return value


Number = Annotated[float, BeforeValidator(finite_number)]
Nonnegative = Annotated[Number, Field(ge=0, le=1e12)]
Ratio = Annotated[Number, Field(ge=0, le=1)]
Name = Annotated[str, Field(min_length=1, max_length=128)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)


class FieldRule(StrictModel):
    name: Name
    permission: Literal['unknown', 'allow', 'protect'] = 'unknown'
    role: Literal['attribute', 'id', 'target', 'time', 'coordinate'] = 'attribute'
    preserve_integer: bool = Field(default=False, strict=True)
    max_abs_change: Nonnegative | None = None
    value_min: Number | None = None
    value_max: Number | None = None

    @model_validator(mode='after')
    def valid_interval(self):
        if self.value_min is not None and self.value_max is not None and self.value_min > self.value_max:
            raise ValueError('字段下界不得大于上界')
        return self


class MethodGrid(StrictModel):
    method: Annotated[str, Field(min_length=1, max_length=32)]
    parameters: Annotated[list[Number], Field(min_length=1, max_length=16)] = [1]


class AttackRequirement(StrictModel):
    attack: Literal['update', 'replace', 'zero', 'delete', 'multifaceted']
    intensity_percent: Literal[10, 30, 50, 70, 90] = 50
    ber_max: Ratio = 0.01


class Protection(StrictModel):
    task: Literal['message', 'presence', 'zero'] = 'message'
    message_bits: Annotated[int, Field(strict=True, ge=1, le=32768)] = 64
    clean_ber_max: Literal[0] = 0
    attacks: Annotated[list[AttackRequirement], Field(max_length=25)] = []


class Utility(StrictModel):
    nrmse_max: Nonnegative | None = None
    downstream_task: Literal['none', 'classification', 'regression', 'scientific'] = 'none'
    target_column: Name | None = None
    feature_columns: Annotated[list[Name], Field(max_length=512)] = []
    task_reference: Annotated[str, Field(max_length=200)] = ''
    task_loss_max: Nonnegative | None = None


class PlanSpec(StrictModel):
    dataset_id: Annotated[str, Field(pattern=r'^d_[a-f0-9]{32}$')]
    name: Annotated[str, Field(min_length=1, max_length=100)] = '新数据候选方案'
    fields: Annotated[list[FieldRule], Field(min_length=1, max_length=512)]
    methods: Annotated[list[MethodGrid], Field(min_length=1, max_length=8)]
    protection: Protection = Protection()
    utility: Utility = Utility()
    parent_plan_id: Annotated[str, Field(pattern=r'^p_[a-f0-9]{32}$')] | None = None

    @model_validator(mode='after')
    def no_duplicates(self):
        for values, label in [(self.fields, '字段'), (self.methods, '方法')]:
            keys=[x.name if isinstance(x, FieldRule) else x.method for x in values]
            if len(keys)!=len(set(keys)):
                raise ValueError(label+'不能重复登记')
        attacks=[(a.attack,a.intensity_percent) for a in self.protection.attacks]
        if len(attacks)!=len(set(attacks)):
            raise ValueError('相同攻击条件不能重复登记')
        if len(self.utility.feature_columns)!=len(set(self.utility.feature_columns)):
            raise ValueError('任务特征列不能重复')
        for m in self.methods:
            if len(m.parameters)!=len(set(m.parameters)):
                raise ValueError('参数点不能重复；不会将重复值作为独立候选')
        return self


class ExecutionSpec(StrictModel):
    plan_id: Annotated[str, Field(pattern=r'^p_[a-f0-9]{32}$')]
    candidate_id: Annotated[str, Field(pattern=r'^c_[a-f0-9]{16}$')]
    message: Annotated[str, Field(pattern=r'^[01]+$', min_length=1, max_length=32768)]
    key: Annotated[str, Field(min_length=8, max_length=256)]
    shehab_profile: Literal['native', 'training_sd'] = 'native'
    scale_task_id: Annotated[str, Field(pattern=r'^u_[a-f0-9]{32}$')] | None = None

    @model_validator(mode='after')
    def scale_reference(self):
        if (self.shehab_profile == 'training_sd') != (self.scale_task_id is not None):
            raise ValueError('尺度相关设置必须且只能关联一个固定模型任务')
        return self
