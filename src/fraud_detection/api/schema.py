from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from fraud_detection.features.build import STRIDE


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    TransactionDT: int = Field(ge=0, lt=STRIDE, description="Seconds offset, as in the dataset")
    TransactionAmt: float = Field(gt=0)
    card1: float | None = None
    addr1: float | None = None
    D1: float | None = None
    ProductCD: str | None = None
    # Any other raw dataset column, such as "C1" or "DeviceType"
    features: dict[str, float | str | None] = Field(default_factory=dict)


class Reason(BaseModel):
    feature: str
    value: float | str | None
    contribution: float  # SHAP value in log-odds; positive pushes towards fraud
    effect: Literal["raises risk", "lowers risk"]


class Thresholds(BaseModel):
    review_above: float | None
    block_above: float


class Prediction(BaseModel):
    fraud_probability: float
    decision: Literal["approve", "review", "block"]
    threshold_used: Thresholds
    reasons: list[Reason]
