"""Separate attack requests: do not change the frozen embedding protocol."""
from typing import Annotated
from pydantic import Field, model_validator
from .schemas import StrictModel, AttackRequirement


class RobustnessPlanSpec(StrictModel):
    plan_id: Annotated[str, Field(pattern=r'^p_[a-f0-9]{32}$')]
    donor_dataset_id: Annotated[str, Field(pattern=r'^d_[a-f0-9]{32}$')] | None = None
    requirements: Annotated[list[AttackRequirement], Field(min_length=1, max_length=25)]

    @model_validator(mode='after')
    def unique_conditions(self):
        keys=[(r.attack,r.intensity_percent) for r in self.requirements]
        if len(keys)!=len(set(keys)):raise ValueError('相同攻击类型和强度不能重复登记')
        return self


class RobustnessRunSpec(StrictModel):
    execution_ids: Annotated[list[Annotated[str, Field(pattern=r'^r_[a-f0-9]{32}$')]], Field(min_length=1,max_length=16)]

    @model_validator(mode='after')
    def unique_runs(self):
        if len(set(self.execution_ids))!=len(self.execution_ids):raise ValueError('执行记录不能重复')
        return self
