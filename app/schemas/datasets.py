from pydantic import BaseModel, ConfigDict
from typing import List, Optional
from datetime import datetime

class DatasetOut(BaseModel):
    id: str
    filename: str
    rows: int
    columns: int
    column_names: List[str]
    uploaded_at: datetime
    status: str

    model_config = ConfigDict(from_attributes=True)

class GroupInfo(BaseModel):
    name: str
    columns: List[str]
    separator: Optional[str] = "_"

class DetectGroupsResponse(BaseModel):
    groups: List[GroupInfo]
