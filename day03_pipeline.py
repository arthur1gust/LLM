"""Day 3: generate, parse, validate and consume a structured result."""
import logging
from collections import Counter
from typing import Protocol
from pydantic import ValidationError
from prompts import build_structured_prompt
from schemas import AnalysisResult, WireResponse

logger = logging.getLogger(__name__)

class PipelineError(ValueError):
    pass

class StructuredClient(Protocol):
    def generate_structured(self, instructions: str, text: str, schema: dict) -> str: ...

def parse_response(raw: str) -> AnalysisResult:
    if not isinstance(raw, str) or not raw.strip():
        raise PipelineError('Модель вернула пустой или нестроковый ответ')
    try:
        return AnalysisResult.model_validate_json(raw)
    except ValidationError as exc:
        issues = exc.errors(include_url=False, include_input=False, include_context=False)
        if any(i['type'] == 'json_invalid' for i in issues):
            raise PipelineError('Невалидный JSON: модель нарушила синтаксис JSON') from None
        details = '; '.join(f"{'.'.join(map(str, i['loc'])) or 'JSON'}: {i['type']}" for i in issues)
        raise PipelineError(f'Ответ не соответствует схеме: {details}') from None

def process_text(text: str, client: StructuredClient) -> AnalysisResult:
    if not isinstance(text, str) or not text.strip():
        raise PipelineError('Входной текст пуст или имеет неправильный тип')
    logger.info('Processing input (%d characters)', len(text))
    system, user = build_structured_prompt(text)
    try:
        raw = client.generate_structured(system, user, WireResponse.model_json_schema())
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
    result = parse_response(raw)
    logger.info('Validated result: category=%s sentiment=%s', result.category, result.sentiment)
    return result

def process_batch(texts, client):
    records = []
    categories, sentiments = Counter(), Counter()
    for index, text in enumerate(texts, 1):
        try:
            result = process_text(text, client)
        except PipelineError as exc:
            logger.error('Example %d: %s', index, exc)
            records.append({'example': index, 'ok': False, 'error': str(exc)})
            continue
        categories[result.category] += 1
        sentiments[result.sentiment] += 1
        records.append({'example': index, 'ok': True, 'result': result.model_dump()})
    return {'records': records, 'stats': {'total': len(records), 'passed': sum(categories.values()),
            'by_category': dict(categories), 'by_sentiment': dict(sentiments)}}
