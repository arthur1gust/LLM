import logging
from collections import Counter
from time import sleep
from typing import Protocol, TypeVar
from pydantic import BaseModel, ValidationError
from day03_pipeline import PipelineError
from prompts import build_classification_prompt
from routing import build_routed_prompt
from schemas import (ClassificationWire, ClassificationResult, AnswerWire,
                     AnswerResult, RoutedResult)

logger = logging.getLogger(__name__)
T = TypeVar('T', bound=BaseModel)

class StructuredClient(Protocol):
    def generate_structured(self, instructions: str, text: str, schema: dict) -> str: ...

class StageError(PipelineError):
    def __init__(self, stage: str, message: str, classification=None):
        super().__init__(message)
        self.stage = stage
        self.classification = classification


def parse_response(raw: str, schema: type[T]) -> T:
    if not isinstance(raw, str) or not raw.strip():
        raise PipelineError('Модель вернула пустой или нестроковый ответ')
    try:
        return schema.model_validate_json(raw)
    except ValidationError as exc:
        issues = exc.errors(include_url=False, include_input=False, include_context=False)
        if any(i['type'] == 'json_invalid' for i in issues):
            raise PipelineError('Невалидный JSON: модель нарушила синтаксис JSON') from None
        details = '; '.join(f"{'.'.join(map(str, i['loc'])) or 'JSON'}: {i['type']}" for i in issues)
        raise PipelineError(f'Ответ не соответствует схеме: {details}') from None


def _request(client, system, user, wire, local):
    try:
        raw = client.generate_structured(system, user, wire.model_json_schema())
    except Exception as exc:
        status = getattr(exc, 'status_code', None)
        code = getattr(exc, 'code', None)
        if status == 429:
            msg = 'HTTP 429: превышен лимит API; повторите запуск позднее'
        elif code == 'json_validate_failed':
            msg = 'API отклонил невалидный JSON модели'
        else:
            msg = f'Ошибка вызова LLM ({type(exc).__name__}, HTTP {status or "—"})'
        raise PipelineError(msg) from None
    return parse_response(raw, local)


def classify_text(text: str, client: StructuredClient) -> ClassificationResult:
    if not isinstance(text, str) or not text.strip():
        raise StageError('input', 'Входной текст пуст или имеет неправильный тип')
    logger.info('Classification: %d characters', len(text))
    system, user = build_classification_prompt(text)
    try:
        result = _request(client, system, user, ClassificationWire, ClassificationResult)
    except PipelineError as exc:
        raise StageError('classification', str(exc)) from None
    logger.info('Classified: category=%s sentiment=%s', result.category, result.sentiment)
    return result


def generate_answer(text: str, classification: ClassificationResult, client: StructuredClient) -> AnswerResult:
    system, user = build_routed_prompt(text, classification)
    logger.info('Routing: %s -> answer generation', classification.category)
    try:
        return _request(client, system, user, AnswerWire, AnswerResult)
    except PipelineError as exc:
        raise StageError('answer', str(exc), classification) from None


def process_text(text: str, client: StructuredClient) -> RoutedResult:
    classification = classify_text(text, client)
    answer = generate_answer(text, classification, client)
    return RoutedResult.model_validate({**classification.model_dump(), **answer.model_dump()})


class PacedClient:
    """Optional fixed pause between API calls, not a retry or quota guarantee."""
    def __init__(self, client: StructuredClient, pause: float):
        self.client, self.pause, self.called = client, pause, False
    def generate_structured(self, instructions, text, schema):
        if self.called and self.pause:
            sleep(self.pause)
        self.called = True
        return self.client.generate_structured(instructions, text, schema)


def process_batch(texts, client, expected_categories=None):
    texts = list(texts)
    expected = [None] * len(texts) if expected_categories is None else list(expected_categories)
    if len(expected) != len(texts):
        raise ValueError('Expected categories must match input count')
    records, categories, sentiments, failures = [], Counter(), Counter(), Counter()
    for index, (text, target) in enumerate(zip(texts, expected), 1):
        record = {'example': index, 'input': text, 'expected_category': target}
        try:
            result = process_text(text, client)
        except StageError as exc:
            logger.error('Example %d (%s): %s', index, exc.stage, exc)
            record.update(ok=False, stage=exc.stage, error=str(exc))
            failures[exc.stage] += 1
            if exc.classification is not None:
                record.update(classification=exc.classification.model_dump(), route=exc.classification.category)
        else:
            categories[result.category] += 1
            sentiments[result.sentiment] += 1
            record.update(ok=True, route=result.category, result=result.model_dump())
        actual = record.get('route')
        if target is not None:
            record['category_match'] = (actual == target) if actual is not None else None
        records.append(record)
    classified = sum('route' in r for r in records)
    labeled = [r for r in records if r.get('expected_category') is not None]
    evaluated = [r for r in labeled if r.get('category_match') is not None]
    correct = sum(r['category_match'] is True for r in evaluated)
    return {'records': records, 'stats': {
        'total': len(records), 'classified': classified, 'passed': sum(categories.values()),
        'by_category': dict(categories), 'by_sentiment': dict(sentiments), 'failed_by_stage': dict(failures),
        'classification_evaluation': {'labeled': len(labeled), 'evaluated': len(evaluated), 'correct': correct,
          'accuracy': correct / len(evaluated) if evaluated else None}
    }}
