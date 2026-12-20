"""Request and response models for the OrderIQ API (spec E v1, REQ-E-1, REQ-E-2).

The request carries model inputs only: no customer, order or contact fields (data minimisation).
"""
from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
City = Literal["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
Weather = Literal["clear", "rain", "heavy_rain"]
Payment = Literal["upi", "card", "cod", "wallet"]
MAX_BATCH = 100


@lru_cache(maxsize=1)
def known_restaurants() -> frozenset[int]:
    return frozenset(int(x) for x in pd.read_csv(ROOT / "data/restaurants.csv")["restaurant_id"])


class OrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    restaurant_id: int = Field(ge=1)
    order_ts: datetime
    city: City
    items: int = Field(ge=1, le=50)
    order_value_inr: float = Field(gt=0, le=50_000)
    distance_km: float | None = Field(default=None, ge=0, le=50)
    rider_load: float | None = Field(default=None, ge=0, le=20)
    weather: Weather
    payment_mode: Payment
    promo_used: Literal[0, 1]

    @field_validator("restaurant_id")
    @classmethod
    def _known_restaurant(cls, v: int) -> int:
        if v not in known_restaurants():
            raise ValueError("unknown restaurant")
        return v


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    orders: list[OrderRequest] = Field(min_length=1, max_length=MAX_BATCH)


class Prediction(BaseModel):
    eta_min: float
    cancel_probability: float
    cancel_flag: bool
    threshold: float
    model_versions: dict[str, str]
    request_id: str


class BatchResponse(BaseModel):
    predictions: list[Prediction]


class AssistRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=1000)


class AssistResponse(BaseModel):
    answer: str
    doc_id: str | None
    refused: bool


# ---- Brief route names (spec E v4, REQ-E-30) -------------------------------------------------------

class EtaResponse(BaseModel):
    eta_minutes: float
    model_version: str


class CancelRiskResponse(BaseModel):
    cancel_probability: float
    flag: int
    threshold: float
    model_version: str


class GuardDecisions(BaseModel):
    input_guard: Literal["passed", "blocked"]
    threshold_guard: Literal["passed", "refused", "not_reached"]
    output_guard: Literal["passed", "blocked", "not_reached"]
    reason: str


class SupportAskResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[str]
    guardrails: GuardDecisions
