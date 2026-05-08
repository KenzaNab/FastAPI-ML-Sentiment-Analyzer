from pydantic import BaseModel
from typing import List, Optional


class TextRequest(BaseModel):
    text: str
    model_config = {"json_schema_extra": {"example": {"text": "I love this product!"}}}


class BatchRequest(BaseModel):
    texts: List[str]


class SentimentResult(BaseModel):
    text: str
    sentiment: str
    confidence: float
    scores: dict


class BatchResult(BaseModel):
    results: List[SentimentResult]
    total: int
    positive_count: int
    negative_count: int
    neutral_count: int


class ModelInfo(BaseModel):
    model_type: str
    accuracy: Optional[float]
    trained_on: int
    labels: List[str]
