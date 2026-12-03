import logging
from collections import Counter
from day04_pipeline import PacedClient, StructuredClient, _request
from day03_pipeline import PipelineError
from prompts import (CHAIN_MEANING, CHAIN_CLASSIFY, CHAIN_FIELDS, CHAIN_ANSWER,
                     CHAIN_CHECK, build_chain_prompt)
from routing import ROUTES
from schemas import (MeaningWire, MeaningResult, RequestClassificationWire,
                     RequestClassification, StructuredFieldsWire, StructuredFields,
                     AnswerWire, AnswerResult, RoutedResult, SelfCheckWire, SelfCheckResult)

logger = logging.getLogger(__name__)
STAGES = ('extract_meaning', 'classify_request', 'build_structured_fields',
          'generate_final_answer', 'self_check')

class StageError(PipelineError):
    def __init__(self, stage, message):
        super().__init__(message)
        self.stage = stage


def process_text(text: str, client: StructuredClient, trace: list | None = None) -> dict:
    """Run the chain once. No automatic retries or correction (Day 6)."""
    trace = [] if trace is None else trace
    if not isinstance(text, str) or not text.strip():
        raise StageError('input', 'Входной текст пуст или имеет неправильный тип')

    def step(stage, instructions, wire, local, **context):
        index = STAGES.index(stage) + 1
        logger.info('[%d/5] %s: start', index, stage)
        system, user = build_chain_prompt(instructions, text, **context)
        try:
            value = _request(client, system, user, wire, local)
        except PipelineError as exc:
            trace.append({'stage': stage, 'ok': False, 'error': str(exc)})
            logger.error('[%d/5] %s: %s', index, stage, exc)
            raise StageError(stage, str(exc)) from None
        trace.append({'stage': stage, 'ok': True, 'result': value.model_dump()})
        logger.info('[%d/5] %s: validated', index, stage)
        return value

    meaning = step('extract_meaning', CHAIN_MEANING, MeaningWire, MeaningResult)
    context = {'meaning': meaning.model_dump()}
    classification = step('classify_request', CHAIN_CLASSIFY, RequestClassificationWire,
                          RequestClassification, **context)
    context['classification'] = classification.model_dump()
    logger.info('Routing: %s | sentiment=%s', classification.category, classification.sentiment)
    fields = step('build_structured_fields', CHAIN_FIELDS, StructuredFieldsWire,
                  StructuredFields, **context)
    context['structured_fields'] = fields.model_dump()
    instructions = f'{CHAIN_ANSWER}\nRoute: {classification.category}\n{ROUTES[classification.category]}'
    answer = step('generate_final_answer', instructions, AnswerWire, AnswerResult, **context)
    result = RoutedResult.model_validate({**classification.model_dump(), **fields.model_dump(), **answer.model_dump()})
    check = step('self_check', CHAIN_CHECK, SelfCheckWire, SelfCheckResult,
                 **context, candidate=result.model_dump())
    trace[-1]['accepted'] = check.passed
    logger.info('Self-check verdict: %s; issues=%d', 'PASS' if check.passed else 'REJECT', len(check.issues))
    return {'result': result.model_dump(), 'self_check': {**check.model_dump(), 'passed': check.passed},
            'ok': check.passed, 'route': classification.category}


def process_batch(texts, client, expected_categories=None):
    texts = list(texts)
    expected = [None]*len(texts) if expected_categories is None else list(expected_categories)
    if len(expected) != len(texts):
        raise ValueError('Expected categories must match input count')
    records, failures, stages = [], Counter(), Counter()
    for index, (text, target) in enumerate(zip(texts, expected), 1):
        logger.info('=== Example %d/%d ===', index, len(texts))
        trace = []
        record = {'example': index, 'input': text, 'expected_category': target, 'trace': trace}
        try:
            record.update(process_text(text, client, trace))
            if not record['ok']:
                record.update(stage='self_check', error='Ответ не прошёл смысловую проверку')
        except StageError as exc:
            record.update(ok=False, stage=exc.stage, error=str(exc))
        for item in trace:
            if item['ok']:
                stages[item['stage']] += 1
                if item['stage'] == 'classify_request':
                    record['route'] = item['result']['category']
        if not record['ok']:
            failures[record['stage']] += 1
        if target is not None:
            record['category_match'] = record['route'] == target if 'route' in record else None
        records.append(record)
    evaluated = [r for r in records if r.get('category_match') is not None]
    correct = sum(r['category_match'] is True for r in evaluated)
    completed = sum('self_check' in r for r in records)
    passed = sum(r['ok'] for r in records)
    return {'records': records, 'stats': {
        'total': len(records), 'completed_chain': completed, 'passed': passed,
        'self_check_rejected': completed-passed,
        'validated_by_stage': {stage: stages[stage] for stage in STAGES},
        'failed_by_stage': dict(failures),
        'classification_evaluation': {'labeled': sum(t is not None for t in expected),
            'evaluated': len(evaluated), 'correct': correct,
            'accuracy': correct/len(evaluated) if evaluated else None}}}
