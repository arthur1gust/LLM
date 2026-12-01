import argparse
import json
import logging
from pathlib import Path
from day02_pipeline import process_text
from prompts import PROMPTS


def compare(texts, client, repeats=1):
    records = []
    for run in range(1, repeats + 1):
        for index, text in enumerate(texts, 1):
            for variant in PROMPTS:
                record = {'run': run, 'example': index, 'variant': variant, 'input': text}
                try:
                    record.update(ok=True, result=process_text(text, client, variant))
                except Exception as exc:
                    # Do not include full API errors: they may contain user data.
                    record.update(ok=False, error_type=type(exc).__name__,
                                  error_code=getattr(exc, 'code', None),
                                  error=str(exc) if isinstance(exc, ValueError) else None)
                records.append(record)
    metrics = {}
    for variant in PROMPTS:
        rows = [r for r in records if r['variant'] == variant]
        passed = [r for r in rows if r['ok']]
        metrics[variant] = {'passed': len(passed), 'total': len(rows),
                            'pass_rate': len(passed) / len(rows) if rows else 0}
    best = max(m['pass_rate'] for m in metrics.values())
    winners = [v for v, m in metrics.items() if m['pass_rate'] == best] if best else []
    return {'metrics': metrics, 'format_leaders': winners, 'records': records}


def main():
    from llm_client import LLMClient
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--output', type=Path, default=Path('prompt_comparison.json'))
    args = parser.parse_args()
    if not 1 <= args.repeats <= 5:
        parser.error('--repeats must be 1..5')
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    texts = json.loads((Path(__file__).parent / 'examples/texts.json').read_text(encoding='utf-8'))
    report = compare(texts, LLMClient(), args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    for variant, m in report['metrics'].items():
        print(f"{variant}: {m['passed']}/{m['total']} ({m['pass_rate']:.0%})")
    print('Format leaders:', ', '.join(report['format_leaders']) or 'none')
    print('Report:', args.output)
    print('Review factual accuracy, key ideas and usefulness manually before choosing a winner.')
    return 0 if report['format_leaders'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
