import json
import unittest
from pathlib import Path
from typing import get_args
from unittest.mock import patch
from day04_pipeline import process_text, process_batch, StageError, PacedClient
from schemas import RequestCategory, ClassificationWire, AnswerWire
from routing import ROUTES


def classification(category='support'):
    return {'summary':'Кратко', 'category':category, 'intent':'Получить помощь',
            'sentiment':'neutral', 'key_points':['А','Б','В']}


class Fake:
    def __init__(self, categories=('support',), answer=None):
        self.categories = iter(categories)
        self.calls = []
        self.answer = answer
    def generate_structured(self, system, user, schema):
        self.calls.append((system, user, schema))
        if 'category' in schema['properties']:
            return json.dumps(classification(next(self.categories)))
        if self.answer is not None:
            return self.answer
        route = system.split('Route: ')[1].splitlines()[0]
        return json.dumps({'final_answer':f'Ответ для {route}'})


class Day4Tests(unittest.TestCase):
    def test_all_routes_defined(self):
        self.assertEqual(set(ROUTES),set(get_args(RequestCategory)))
        self.assertEqual(len(set(ROUTES.values())),5)

    def test_two_calls_and_schema(self):
        client = Fake()
        result = process_text('Вопрос',client)
        self.assertEqual(len(client.calls),2)
        self.assertEqual(client.calls[0][2],ClassificationWire.model_json_schema())
        self.assertEqual(client.calls[1][2],AnswerWire.model_json_schema())
        self.assertEqual(result.intent,'Получить помощь')
        self.assertIn('Получить помощь',client.calls[1][1])
        self.assertIn('Вопрос',client.calls[1][1])

    def test_same_input_different_route(self):
        outputs, prompts = set(), set()
        for category in ROUTES:
            with self.subTest(category=category):
                client = Fake([category])
                result = process_text('Один и тот же текст',client)
                self.assertEqual(result.category,category)
                self.assertIn(ROUTES[category],client.calls[1][0])
                outputs.add(result.final_answer)
                prompts.add(client.calls[1][0])
        self.assertEqual(len(outputs),5)
        self.assertEqual(len(prompts),5)

    def test_ten_labeled_examples(self):
        examples = json.loads((Path(__file__).parents[1]/'examples/day04_texts.json').read_text(encoding='utf-8'))
        categories = [x['expected_category'] for x in examples]
        self.assertEqual(len(examples),10)
        self.assertEqual(set(categories),set(ROUTES))
        client = Fake(categories)
        report = process_batch([x['text'] for x in examples],client,categories)
        self.assertEqual(report['stats']['passed'],10)
        self.assertEqual(report['stats']['classified'],10)
        self.assertEqual(report['stats']['classification_evaluation']['correct'],10)
        self.assertEqual(len(client.calls),20)
        self.assertEqual(report['stats']['by_category'],{k:2 for k in ROUTES})

    def test_wrong_category_counted(self):
        report = process_batch(['text'],Fake(['sales']),['support'])
        self.assertFalse(report['records'][0]['category_match'])
        self.assertEqual(report['stats']['classification_evaluation']['accuracy'],0)

    def test_invalid_classification_blocks_second_call(self):
        for bad in ['not json', json.dumps(classification('unknown')), json.dumps({**classification(),'intent':1}),json.dumps({k:v for k,v in classification().items() if k!='intent'})]:
            with self.subTest(bad=bad):
                client = Fake()
                def broken(*args):
                    client.calls.append(args)
                    return bad
                client.generate_structured = broken
                with self.assertRaises(StageError) as ctx:
                    process_text('text',client)
                self.assertEqual(ctx.exception.stage,'classification')
                self.assertEqual(len(client.calls),1)

    def test_invalid_answer_retains_classification(self):
        for bad in ['{}','not JSON',json.dumps({'final_answer':123}),json.dumps({'final_answer':'x'*351})]:
            with self.subTest(bad=bad):
                report=process_batch(['text'],Fake(answer=bad),['support'])
                row=report['records'][0]
                self.assertFalse(row['ok'])
                self.assertEqual(row['stage'],'answer')
                self.assertEqual(row['route'],'support')
                self.assertEqual(report['stats']['classified'],1)
                self.assertEqual(report['stats']['passed'],0)

    def test_batch_continues_after_failure(self):
        class Flaky(Fake):
            def generate_structured(self,*args):
                if not self.calls:
                    self.calls.append(args)
                    return '{bad'
                return super().generate_structured(*args)
        report=process_batch(['a','b'],Flaky(),['support','support'])
        self.assertEqual(report['stats']['passed'],1)
        self.assertEqual(report['stats']['failed_by_stage'],{'classification':1})
        self.assertEqual(report['stats']['classification_evaluation']['evaluated'],1)

    def test_rate_limit(self):
        class RateLimit(Exception): status_code=429
        class Limited(Fake):
            def generate_structured(self,*args): raise RateLimit('private')
        with self.assertRaisesRegex(StageError,'HTTP 429'):
            process_text('text',Limited())

    def test_empty_input(self):
        client=Fake()
        with self.assertRaises(StageError) as ctx: process_text(' ',client)
        self.assertEqual(ctx.exception.stage,'input')
        self.assertEqual(client.calls,[])

    def test_pacing(self):
        with patch('day04_pipeline.sleep') as sleeper:
            process_text('text',PacedClient(Fake(),5))
            sleeper.assert_called_once_with(5)

    def test_unlabeled(self):
        report=process_batch(['text'],Fake())
        self.assertIsNone(report['stats']['classification_evaluation']['accuracy'])
        self.assertNotIn('category_match',report['records'][0])

if __name__ == '__main__': unittest.main()
