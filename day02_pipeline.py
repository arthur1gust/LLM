import argparse
import json
import logging
from pathlib import Path
from typing import Protocol

from prompts import DEFAULT_PROMPT, PROMPTS, SUMMARY_MAX, RESPONSE_MAX, build_prompt

logger = logging.getLogger(__name__)


class TextClient(Protocol):
    def generate(self, instructions: str, text: str) -> str: ...


def process_text(text: str, client: TextClient, variant: str = DEFAULT_PROMPT) -> dict:
    if not text.strip():
        raise ValueError('Input text is empty')
    logger.info('Processing input (%d characters)', len(text))
    system, user = build_prompt(text, variant)
    raw = client.generate(system, user)
    if not raw or not raw.strip():
        raise ValueError('Model returned an empty response')
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise ValueError('Expected a JSON object')
    for field in ('summary', 'response'):
        if not isinstance(result.get(field), str) or not result[field].strip():
            raise ValueError(f'Invalid field: {field}')
    if set(result) != {'summary', 'key_points', 'response'}:
        raise ValueError('Unexpected or missing JSON fields')
    for field, limit in (('summary', SUMMARY_MAX), ('response', RESPONSE_MAX)):
        if len(result[field]) > limit:
            raise ValueError(f'{field} exceeds {limit} characters')
    points = result.get('key_points')
    if not isinstance(points, list) or len(points) != 3 or not all(
        isinstance(p, str) and p.strip() for p in points
    ):
        raise ValueError('Expected exactly three non-empty key points')
    logger.info('Text processed successfully')
    return {key: result[key] for key in ('summary', 'key_points', 'response')}


def main() -> int:
    from llm_client import LLMClient
    parser = argparse.ArgumentParser(description='Day 2 LLM text pipeline')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--text')
    group.add_argument('--file', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--prompt', choices=PROMPTS, default=DEFAULT_PROMPT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    try:
        if args.text is not None:
            texts = [args.text]
        elif args.file is not None:
            texts = [args.file.read_text(encoding='utf-8')]
        else:
            texts = json.loads((Path(__file__).parent / 'examples' / 'texts.json').read_text(encoding='utf-8'))
        client = LLMClient()
        results = []
        for index, text in enumerate(texts, 1):
            result = process_text(text, client, args.prompt)
            results.append({'input': text, **result})
            print(f'\n--- Example {index} ---')
            print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
        return 0
    except Exception as exc:
        logger.error('Pipeline failed: %s', exc)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
