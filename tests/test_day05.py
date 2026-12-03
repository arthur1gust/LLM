import json
import unittest
from pathlib import Path
from pipeline import process_text, process_batch, STAGES, StageError, PacedClient
from routing import ROUTES
from schemas import (MeaningWire, RequestClassificationWire, StructuredFieldsWire,
                     AnswerWire, SelfCheckWire)
from unittest.mock import patch

MEANING = {'facts':['Есть 60 минут'], 'goal':'Учить английский', 'constraints':['Ровно 60 минут']}
CLASSIFICATION = {'category':'general_question','intent':'Составить план','sentiment':'neutral'}
FIELDS = {'summary':'План английского на час','key_points':['Английский','60 минут','Разговорная речь']}
ANSWER = {'final_answer':'30 минут речи, 15 минут словаря, 15 минут аудирования.'}
CHECK = {'no_contradictions':True,'important_details_preserved':True,'constraints_respected':True,
         'no_unsupported_claims':True,'issues':[]}
WIRES = [MeaningWire, RequestClassificationWire, StructuredFieldsWire, AnswerWire, SelfCheckWire]

class Fake:
    def __init__(self, categories=None, changes=None):
        self.calls = []
        self.categories = iter(categories or ['general_question']*20)
        self.changes = changes or {}
    def generate_structured(self, system, user, schema):
        context = json.loads(user.split('\n',1)[1])
        stage = next(i for i, wire in enumerate(WIRES) if schema == wire.model_json_schema())
        self.calls.append((system, context, schema, stage))
        if stage == 1:
            result = {**CLASSIFICATION,'category':next(self.categories)}
        else:
            result = [MEANING, None, FIELDS, ANSWER, CHECK][stage]
        replacement = self.changes.get((len(self.calls),stage), self.changes.get(stage, result))
        if isinstance(replacement, Exception): raise replacement
        return replacement if isinstance(replacement,str) else json.dumps(replacement)

class Day5Tests(unittest.TestCase):
    def test_five_calls_and_contracts(self):
        client = Fake(); trace=[]
        row=process_text('Текст',client,trace)
        self.assertTrue(row['ok'])
        self.assertEqual([x[2] for x in client.calls],[w.model_json_schema() for w in WIRES])
        self.assertEqual([x['stage'] for x in trace],list(STAGES))
    def test_context_propagation(self):
        client=Fake(); process_text('Исходник',client)
        for _,context,_,_ in client.calls: self.assertEqual(context['original_input'],'Исходник')
        self.assertEqual(client.calls[1][1]['meaning'],MEANING)
        self.assertEqual(client.calls[2][1]['classification'],CLASSIFICATION)
        self.assertEqual(client.calls[3][1]['structured_fields'],FIELDS)
        self.assertEqual(client.calls[4][1]['candidate']['final_answer'],ANSWER['final_answer'])
        self.assertEqual(client.calls[3][1]['meaning'],MEANING)
    def test_all_routes(self):
        for category in ROUTES:
            client=Fake([category]); row=process_text('Текст',client)
            self.assertEqual(row['route'],category)
            self.assertIn(ROUTES[category],client.calls[3][0])
    def test_six_examples(self):
        rows=json.loads((Path(__file__).parents[1]/'examples/day05_texts.json').read_text(encoding='utf-8'))
        self.assertEqual(len(rows),6)
        cats=[r['expected_category'] for r in rows]
        self.assertEqual(set(cats),set(ROUTES))
        client=Fake(cats); report=process_batch([r['text'] for r in rows],client,cats)
        self.assertEqual(report['stats']['passed'],6)
        self.assertEqual(report['stats']['completed_chain'],6)
        self.assertEqual(report['stats']['classification_evaluation']['accuracy'],1)
        self.assertEqual(len(client.calls),30)
    def test_reject_each_failed_check(self):
        for key in CHECK:
            with self.subTest(key=key):
                value=['Проблема'] if key=='issues' else False
                report=process_batch(['text'],Fake(changes={4:{**CHECK,key:value}}))
                row=report['records'][0]
                self.assertFalse(row['ok']); self.assertEqual(row['stage'],'self_check')
                self.assertEqual(report['stats']['completed_chain'],1)
                self.assertEqual(report['stats']['self_check_rejected'],1)
                self.assertIn('result',row)
    def test_bad_json_every_stage(self):
        for i in range(5):
            with self.subTest(stage=i):
                client=Fake(changes={i:'{bad'})
                row=process_batch(['text'],client)['records'][0]
                self.assertFalse(row['ok']); self.assertEqual(row['stage'],STAGES[i])
                self.assertEqual(len(client.calls),i+1)
                self.assertEqual(len(row['trace']),i+1)
    def test_missing_fields(self):
        client=Fake(changes={0:{'facts':['a'],'goal':'b'}})
        with self.assertRaisesRegex(StageError,'constraints: missing'): process_text('text',client)
    def test_wrong_boolean(self):
        row=process_batch(['text'],Fake(changes={4:{**CHECK,'no_contradictions':'true'}}))['records'][0]
        self.assertEqual(row['stage'],'self_check'); self.assertFalse(row['ok'])
        self.assertNotIn('self_check',row)
    def test_long_answer_stops_before_review(self):
        client=Fake(changes={3:{'final_answer':'a'*351}})
        row=process_batch(['text'],client)['records'][0]
        self.assertEqual(row['stage'],'generate_final_answer'); self.assertEqual(len(client.calls),4)
        self.assertEqual(row['route'],'general_question')
    def test_batch_continues_after_api_error(self):
        class RateLimit(Exception): status_code=429
        client=Fake(changes={(1,0):RateLimit('secret')})
        report=process_batch(['a','b'],client)
        self.assertEqual(report['stats']['passed'],1)
        self.assertEqual(report['stats']['failed_by_stage'],{'extract_meaning':1})
        self.assertIn('429',report['records'][0]['error']); self.assertNotIn('secret',report['records'][0]['error'])
    def test_classification_accuracy_independent_of_answer(self):
        report=process_batch(['a'],Fake(['sales'],{3:'{bad'}),['sales'])
        self.assertEqual(report['stats']['classification_evaluation']['accuracy'],1)
        self.assertEqual(report['stats']['passed'],0)
    def test_wrong_category(self):
        report=process_batch(['a'],Fake(['sales']),['support'])
        self.assertEqual(report['stats']['classification_evaluation']['accuracy'],0)
    def test_empty_input(self):
        client=Fake(); row=process_batch([' '],client)['records'][0]
        self.assertEqual(row['stage'],'input'); self.assertEqual(client.calls,[])
    def test_pause_between_calls(self):
        with patch('day04_pipeline.sleep') as sleeper:
            process_text('text',PacedClient(Fake(),10))
            self.assertEqual(sleeper.call_count,4)
    def test_unlabeled(self):
        report=process_batch(['text'],Fake())
        self.assertIsNone(report['stats']['classification_evaluation']['accuracy'])

if __name__=='__main__': unittest.main()
