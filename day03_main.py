import argparse
import json
import logging
from pathlib import Path
from day03_pipeline import process_batch, process_text


def main() -> int:
    from llm_client import LLMClient
    parser = argparse.ArgumentParser(description='Day 3 structured LLM pipeline')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--text')
    group.add_argument('--file', type=Path)
    parser.add_argument('--output', type=Path, default=Path('day03_results.json'))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    try:
        if args.text is not None:
            texts = [args.text]
        elif args.file is not None:
            texts = [args.file.read_text(encoding='utf-8')]
        else:
            texts = json.loads((Path(__file__).parent / 'examples/day03_texts.json').read_text(encoding='utf-8'))
        report = process_batch(texts, LLMClient())
        for record in report['records']:
            print(f"\n--- Example {record['example']} ---")
            if record['ok']:
                result = record['result']
                print(f"Категория: {result['category']} | Тональность: {result['sentiment']}")
                print('Краткое содержание:', result['summary'])
                for i, point in enumerate(result['key_points'], 1):
                    print(f'{i}. {point}')
                print('Ответ пользователю:', result['final_answer'])
            else:
                print('Ошибка:', record['error'])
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
