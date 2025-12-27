from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class PredictRequest(BaseModel):
    fact: str = Field(min_length=1)

class ScoredLabel(BaseModel):
                                       
    label: str
    p: float
                     
    title: Optional[str] = None
    text: Optional[str] = None

class StatuteResponse(BaseModel):
    id: str
    title: Optional[str] = None
    text: str

class PredictResponse(BaseModel):
    charges: List[ScoredLabel]
    articles: List[ScoredLabel]
    term_bucket: str
    term_p: float
    meta: Dict[str, Any] = {}
