import json
import unittest
from day02_pipeline import process_text

class FakeClient:
    def __init__(self, output):
        self.output = output
        self.calls = []

    def generate(self, instructions, text):
        self.calls.append((instructions, text))
        return self.output


class PipelineTests(unittest.TestCase):
    def test_three_examples(self):
        from pathlib import Path
        texts = json.loads((Path(__file__).parents[1] / 'examples/texts.json').read_text(encoding='utf-8'))
        for text in texts:
            with self.subTest(text=text):
                expected = {'summary': 'Summary', 'key_points': ['A', 'B', 'C'], 'response': 'Answer'}
                client = FakeClient(json.dumps(expected))
                self.assertEqual(process_text(text, client), expected)
                self.assertEqual(
                    client.calls[0][1],
                    f"Analyze the following text:\n"
                    f"--- BEGIN INPUT ---\n"
                    f"{text}\n"
                    f"--- END INPUT ---"
                )
                self.assertEqual(len(client.calls), 1)

    def test_empty_input(self):
        client = FakeClient('')
        with self.assertRaises(ValueError):
            process_text(' ', client)
        self.assertEqual(client.calls, [])

    def test_empty_output(self):
        with self.assertRaises(ValueError):
            process_text('hello', FakeClient(''))

    def test_invalid_json(self):
        with self.assertRaises(ValueError):
            process_text('hello', FakeClient('not json'))

    def test_invalid_points(self):
        with self.assertRaises(ValueError):
            process_text('hello', FakeClient('{"summary":"a","response":"b","key_points":["c"]}'))

    def test_missing_field(self):
        with self.assertRaises(ValueError):
            process_text('hello', FakeClient('{}'))
