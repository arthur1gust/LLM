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

# День 4: новый классификатор, старые схемы сохранены для регрессии.
RequestCategory = Literal['support', 'feedback', 'complaint', 'sales', 'general_question']

class ClassificationWire(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    summary: str
    category: RequestCategory
    intent: str
    sentiment: Sentiment
    key_points: list[str]

class ClassificationResult(ClassificationWire):
    summary: Annotated[NonBlank, Field(max_length=SUMMARY_MAX)]
    intent: Annotated[NonBlank, Field(max_length=120)]
    key_points: Annotated[list[NonBlank], Field(min_length=KEY_POINTS_COUNT, max_length=KEY_POINTS_COUNT)]

class AnswerWire(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    final_answer: str

class AnswerResult(AnswerWire):
    final_answer: Annotated[NonBlank, Field(max_length=RESPONSE_MAX)]

class RoutedResult(ClassificationResult):
    final_answer: Annotated[NonBlank, Field(max_length=RESPONSE_MAX)]

# День 5: независимые контракты для шагов цепочки.
class MeaningWire(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    facts: list[str]
    goal: str
    constraints: list[str]

class MeaningResult(MeaningWire):
    facts: Annotated[list[NonBlank], Field(min_length=1)]
    goal: NonBlank
    constraints: list[NonBlank]

class RequestClassificationWire(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    category: RequestCategory
    intent: str
    sentiment: Sentiment

class RequestClassification(RequestClassificationWire):
    intent: Annotated[NonBlank, Field(max_length=120)]

class StructuredFieldsWire(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    summary: str
    key_points: list[str]

class StructuredFields(StructuredFieldsWire):
    summary: Annotated[NonBlank, Field(max_length=SUMMARY_MAX)]
    key_points: Annotated[list[NonBlank], Field(min_length=KEY_POINTS_COUNT, max_length=KEY_POINTS_COUNT)]

class SelfCheckWire(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    no_contradictions: bool
    important_details_preserved: bool
    constraints_respected: bool
    no_unsupported_claims: bool
    issues: list[str]

class SelfCheckResult(SelfCheckWire):
    issues: list[NonBlank]

    @property
    def passed(self) -> bool:
        # Вычисляем решение сами, не просим модель дублировать его в JSON.
        return (self.no_contradictions and self.important_details_preserved
                and self.constraints_respected and self.no_unsupported_claims
                and not self.issues)
