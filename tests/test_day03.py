import json
import unittest
from pathlib import Path
from day03_pipeline import (
    parse_response,
    process_batch,
    process_text,
    PipelineError
)
from schemas import WireResponse

VALID = {'summary':'Summary','category':'technical','sentiment':'neutral','key_points':['A','B','C'],'final_answer':'Answer'}

class Fake:
    def __init__(self, raw=None):
        self.raw = json.dumps(VALID) if raw is None else raw
        self.calls = []
    def generate_structured(self, instructions, text, schema):
        self.calls.append((instructions,text,schema))
        return self.raw

class Day3Tests(unittest.TestCase):
    def test_five_examples(self):
        texts = json.loads((Path(__file__).parents[1]/'examples/day03_texts.json').read_text(encoding='utf-8'))
        self.assertEqual(len(texts),5)
        client = Fake()
        report = process_batch(texts,client)
        self.assertEqual(report['stats']['passed'],5)
        self.assertEqual(report['stats']['by_category'],{'technical':5})
        self.assertEqual(report['stats']['by_sentiment'],{'neutral':5})
        self.assertEqual(report['records'][0]['result']['final_answer'],'Answer')
        self.assertEqual(len(client.calls),5)
    def test_schema_sent(self):
        client = Fake()
        self.assertEqual(process_text('test',client).model_dump(),VALID)
        schema = client.calls[0][2]
        self.assertEqual(set(schema['required']),set(VALID))
        self.assertFalse(schema['additionalProperties'])
        self.assertEqual(schema,WireResponse.model_json_schema())
    def test_invalid_json(self):
        with self.assertRaisesRegex(PipelineError,'Невалидный JSON'): parse_response('{broken')
    def test_missing_field(self):
        with self.assertRaisesRegex(PipelineError,'final_answer: missing'): parse_response(json.dumps({k:v for k,v in VALID.items() if k!='final_answer'}))
    def test_wrong_type(self):
        with self.assertRaisesRegex(PipelineError,'summary: string_type'): parse_response(json.dumps({**VALID,'summary':123}))
    def test_invalid_enum(self):
        with self.assertRaises(PipelineError): parse_response(json.dumps({**VALID,'category':'unknown'}))
    def test_invalid_sentiment(self):
        with self.assertRaises(PipelineError): parse_response(json.dumps({**VALID,'sentiment':'mixed'}))
    def test_extra_field(self):
        with self.assertRaises(PipelineError): parse_response(json.dumps({**VALID,'extra':1}))
    def test_length_limits(self):
        for key, value in [('summary','x'*181),('final_answer','x'*351),('key_points',['a','b']),('key_points',['a','b',' '])]:
            with self.subTest(key=key,value=value), self.assertRaises(PipelineError): parse_response(json.dumps({**VALID,key:value}))
    def test_empty_output(self):
        with self.assertRaises(PipelineError): parse_response(' ')
    def test_empty_input(self):
        client=Fake()
        with self.assertRaises(PipelineError): process_text(' ',client)
        self.assertFalse(client.calls)
    def test_batch_continues(self):
        class Flaky(Fake):
            def generate_structured(self,*args):
                if not self.calls:
                    self.calls.append(args)
                    return '{bad'
                return super().generate_structured(*args)
        report=process_batch(['a','b'],Flaky())
        self.assertEqual(report['stats']['passed'],1)
        self.assertFalse(report['records'][0]['ok'])
    def test_rate_limit(self):
        class RateError(Exception): status_code=429
        class Limited(Fake):
            def generate_structured(self,*args): raise RateError('secret')
        with self.assertRaisesRegex(PipelineError,'HTTP 429'): process_text('text',Limited())
    def test_api_json_error(self):
        class APIError(Exception):
            status_code=400
            code='json_validate_failed'
        class Broken(Fake):
            def generate_structured(self,*args): raise APIError('secret')
        with self.assertRaisesRegex(PipelineError,'API отклонил'): process_text('text',Broken())
