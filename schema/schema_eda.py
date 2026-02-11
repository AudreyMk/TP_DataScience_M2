from pydantic import BaseModel
from typing import List, Optional


class EDASummaryRequest(BaseModel):
    dataset_id: str


class GroupByRequest(BaseModel):
    dataset_id: str
    by: str
    metrics: List[str]


class CorrelationRequest(BaseModel):
    dataset_id: str
    top_n: Optional[int] = 5

