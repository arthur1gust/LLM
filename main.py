import argparse
import json
import logging
import math
from pathlib import Path
from pipeline import PacedClient, process_batch


def main() -> int:
    parser = argparse.ArgumentParser(description='Day 5 multi-step LLM chain')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--text')
    group.add_argument('--file', type=Path)
    parser.add_argument('--output', type=Path, default=Path('day05_results.json'))
    parser.add_argument('--pause', type=float, default=10, help='Пауза между API-запросами, секунды')
    args = parser.parse_args()
    if not math.isfinite(args.pause) or args.pause < 0:
        parser.error('--pause must be finite and non-negative')
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    try:
        from llm_client import LLMClient
        expected = None
        if args.text is not None:
            texts = [args.text]
        elif args.file is not None:
            texts = [args.file.read_text(encoding='utf-8')]
        else:
            examples = json.loads((Path(__file__).parent/'examples/day05_texts.json').read_text(encoding='utf-8'))
            texts = [x['text'] for x in examples]
            expected = [x['expected_category'] for x in examples]
        report = process_batch(texts, PacedClient(LLMClient(), args.pause), expected)
        for row in report['records']:
            print(f"\n--- Example {row['example']} ---")
            for stage in row['trace']:
                print(stage['stage'] + ':', 'validated' if stage['ok'] else 'ERROR')
            if 'route' in row:
                print('Маршрут:', row['route'])
            if row.get('category_match') is not None:
                print('Совпадение категории:', row['category_match'])
            if row['ok']:
                result = row['result']
                print('Intent:', result['intent'])
                print('Краткое содержание:', result['summary'])
                for i, point in enumerate(result['key_points'], 1): print(f'{i}. {point}')
                print('Ответ пользователю:', result['final_answer'])
                print('Self-check: PASS (оценка модели)')
            else:
                print('Ошибка:', row['stage'], row['error'])
                if 'self_check' in row:
                    print('Self-check: REJECT; замечания:', row['self_check']['issues'])
                    print('Кандидат ответа сохранён в отчёте, но не принят.')
        print('\nСтатистика:', json.dumps(report['stats'], ensure_ascii=False, indent=2))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print('Report:', args.output)
        return 0 if report['stats']['passed'] == report['stats']['total'] and report['stats']['total'] else 1
    except Exception as exc:
        logging.error('Pipeline setup/output failed: %s', type(exc).__name__)
        return 1

if __name__ == '__main__':
    raise SystemExit(main())
