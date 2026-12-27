from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator


class DataConfig(BaseModel):
    raw_dir: Path
    processed_dir: Path


class SplitConfig(BaseModel):
    train: float = Field(gt=0, lt=1)
    val: float = Field(gt=0, lt=1)

    @model_validator(mode="after")
    def leave_room_for_test(self):
        if self.train + self.val >= 1:
            raise ValueError("train + val must be below 1 so that test is not empty")
        return self


class CostConfig(BaseModel):
    false_positive: float = Field(default=15.0, gt=0)
    review: float = Field(default=3.0, gt=0)


class Config(BaseModel):
    data: DataConfig
    split: SplitConfig
    costs: CostConfig = CostConfig()


def load_config(path: str | Path = "configs/config.yaml") -> Config:
    return Config.model_validate(yaml.safe_load(Path(path).read_text()))
