import os
from dotenv import load_dotenv
from openai import OpenAI


class LLMClient:
    def __init__(self):
        load_dotenv()
        api_key = os.getenv('GROQ_API_KEY')
        if not api_key or not api_key.strip():
            raise ValueError('Set GROQ_API_KEY in .env')
        self.model = os.getenv('GROQ_MODEL', 'openai/gpt-oss-20b')
        self.client = OpenAI(
            api_key=api_key,
            base_url='https://api.groq.com/openai/v1',
            timeout=30.0,
            max_retries=0,
        )

    def generate(self, instructions: str, text: str) -> str:
        return self._generate(instructions, text, {"type": "json_object"})

    def generate_structured(self, instructions: str, text: str, schema: dict) -> str:
        return self._generate(instructions, text, {
            "type": "json_schema",
            "json_schema": {"name": "text_analysis", "strict": True, "schema": schema},
        })

    def _generate(self, instructions: str, text: str, response_format: dict) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {'role': 'system', 'content': instructions},
                {'role': 'user', 'content': text},
            ],
            response_format=response_format,
            max_completion_tokens=2048,
        )
        if not response.choices:
            raise ValueError('Model returned no choices')
        choice = response.choices[0]
        if choice.finish_reason != 'stop':
            raise ValueError(f'Incomplete response: {choice.finish_reason}')
        return choice.message.content or ''
