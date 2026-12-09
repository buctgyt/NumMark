from typing import Annotated, Literal
from pydantic import Field, model_validator
from .schemas import StrictModel, Number


class UtilityTaskSpec(StrictModel):
    plan_id: Annotated[str, Field(pattern=r'^p_[a-f0-9]{32}$')]
    model: Literal['ridge', 'extra_trees'] = 'extra_trees'
    train_fraction: Annotated[Number, Field(ge=.5,le=.9)] = .7
    split: Literal['row_order','time_order'] = 'row_order'
    time_column: str | None = None

    @model_validator(mode='after')
    def coherent_split(self):
        if (self.split=='time_order') != bool(self.time_column):
            raise ValueError('时间划分必须指定时间列；行序划分不接受时间列')
        return self


class UtilityRunSpec(StrictModel):
    execution_ids: Annotated[list[Annotated[str,Field(pattern=r'^r_[a-f0-9]{32}$')]],Field(min_length=1,max_length=16)]

    @model_validator(mode='after')
    def unique_ids(self):
        if len(set(self.execution_ids))!=len(self.execution_ids):raise ValueError('执行记录不能重复')
        return self
