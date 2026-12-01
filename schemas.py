from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from prompts import SUMMARY_MAX, RESPONSE_MAX, KEY_POINTS_COUNT

Category = Literal['support', 'technical', 'education', 'finance', 'general']
Sentiment = Literal['positive', 'neutral', 'negative']
NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

class WireResponse(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    summary: str
    category: Category
    sentiment: Sentiment
    key_points: list[str]
    final_answer: str

class AnalysisResult(WireResponse):
    summary: Annotated[NonBlank, Field(max_length=SUMMARY_MAX)]
    key_points: Annotated[list[NonBlank], Field(min_length=KEY_POINTS_COUNT, max_length=KEY_POINTS_COUNT)]
    final_answer: Annotated[NonBlank, Field(max_length=RESPONSE_MAX)]
