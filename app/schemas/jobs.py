from pydantic import BaseModel, ConfigDict, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
from backend.app.schemas.datasets import GroupInfo

class DecodeRequest(BaseModel):
    groups: List[GroupInfo]
    policy: str = Field("mark_ambiguous", description="strict, mark_ambiguous, return_candidates, select_first")
    probability_mode: bool = False
    threshold: float = Field(0.7, ge=0.0, le=1.0)

class JobOut(BaseModel):
    id: str
    dataset_id: str
    user_id: str
    groups: List[GroupInfo]
    policy: str
    probability_mode: bool
    threshold: float
    valid_count: int
    ambiguous_count: int
    unknown_count: int
    invalid_count: int
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)

class ResultOut(BaseModel):
    id: str
    job_id: str
    dataset_id: str
    row_index: int
    group_name: str
    decoded_value: Optional[str]
    status: str
    confidence: float
    reason: str
    candidates: List[str]
    original_values: Dict[str, Any]

    model_config = ConfigDict(from_attributes=True)

class StatsOut(BaseModel):
    valid_count: int
    ambiguous_count: int
    unknown_count: int
    invalid_count: int
    total_count: int
    valid_percent: float
    ambiguous_percent: float
    unknown_percent: float
    invalid_percent: float
