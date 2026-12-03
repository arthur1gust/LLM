import argparse
import json
import logging
import math
from pathlib import Path
from day04_pipeline import PacedClient, process_batch


def main() -> int:
    parser = argparse.ArgumentParser(description='Day 4 LLM classification and routing')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--text')
    group.add_argument('--file', type=Path, help='Один текстовый файл UTF-8')
    parser.add_argument('--output', type=Path, default=Path('day04_results.json'))
    parser.add_argument('--pause', type=float, default=0, help='Пауза между API-запросами в секундах')
    args = parser.parse_args()
    if not math.isfinite(args.pause) or args.pause < 0:
        parser.error('--pause must be a finite non-negative number')
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    try:
        from llm_client import LLMClient
        expected = None
        if args.text is not None:
            texts = [args.text]
        elif args.file is not None:
            texts = [args.file.read_text(encoding='utf-8')]
        else:
            examples = json.loads((Path(__file__).parent / 'examples/day04_texts.json').read_text(encoding='utf-8'))
            texts = [x['text'] for x in examples]
            expected = [x['expected_category'] for x in examples]
        report = process_batch(texts, PacedClient(LLMClient(), args.pause), expected)
        for record in report['records']:
            print(f"\n--- Example {record['example']} ---")
            if record['ok']:
                result = record['result']
                print(f"Категория: {result['category']} | Тональность: {result['sentiment']}")
                print('Intent:', result['intent'])
                print('Маршрут:', record['route'])
                print('Краткое содержание:', result['summary'])
                for i, point in enumerate(result['key_points'], 1):
                    print(f'{i}. {point}')
                print('Ответ пользователю:', result['final_answer'])
            else:
                print(f"Ошибка ({record['stage']}): {record['error']}")
                if 'route' in record:
                    print('Маршрут до ошибки:', record['route'])
            if record['expected_category'] is not None:
                print('Ожидаемая категория:', record['expected_category'], '| Совпадение:', record['category_match'])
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
