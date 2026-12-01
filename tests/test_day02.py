import json
import unittest
from day02_pipeline import process_text
from prompts import PROMPTS, SUMMARY_MAX, RESPONSE_MAX, build_prompt
from compare_prompts import compare

VALID = {'summary': 'Summary', 'key_points': ['A', 'B', 'C'], 'response': 'Answer'}

class Fake:
    def __init__(self, result=None):
        self.result = VALID if result is None else result
    def generate(self, instructions, text):
        return json.dumps(self.result)

class Day2Tests(unittest.TestCase):
    def test_distinct_prompts(self):
        self.assertEqual(len({build_prompt('test', v)[0] for v in PROMPTS}), 3)
    def test_user_template(self):
        self.assertIn('{example}', build_prompt('{example}')[1])
    def test_summary_limit(self):
        with self.assertRaisesRegex(ValueError, 'summary exceeds'):
            process_text('text', Fake({**VALID, 'summary': 'x' * (SUMMARY_MAX+1)}))
    def test_response_limit(self):
        with self.assertRaisesRegex(ValueError, 'response exceeds'):
            process_text('text', Fake({**VALID, 'response': 'x' * (RESPONSE_MAX+1)}))
    def test_boundaries(self):
        result = {**VALID, 'summary': 'x'*SUMMARY_MAX, 'response': 'x'*RESPONSE_MAX}
        self.assertEqual(process_text('text', Fake(result)), result)
    def test_extra_field(self):
        with self.assertRaises(ValueError):
            process_text('text', Fake({**VALID, 'extra': 1}))
    def test_comparison_tie(self):
        report = compare(['a','b','c'], Fake())
        self.assertEqual(len(report['records']), 9)
        self.assertEqual(set(report['format_leaders']), set(PROMPTS))
    def test_comparison_continues(self):
        class Flaky(Fake):
            calls = 0
            def generate(self, instructions, text):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError('API error')
                return super().generate(instructions, text)
        report = compare(['a','b','c'], Flaky())
        self.assertEqual(len(report['records']), 9)
        self.assertEqual(report['metrics']['basic']['passed'], 2)
        self.assertEqual(set(report['format_leaders']), {'explicit','few_shot'})
