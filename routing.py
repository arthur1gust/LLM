"""Explicit category-to-instruction mapping. No model call here."""
import json
from typing import get_args
from prompts import ANSWER_SYSTEM, USER_TEMPLATE
from schemas import ClassificationResult, RequestCategory

ROUTES: dict[RequestCategory, str] = {
    'support': 'Give structured troubleshooting steps. Start with safe checks, then request missing details or suggest escalation. Do not assume the root cause.',
    'feedback': 'Thank the user for specific feedback. Acknowledge the suggestion or praise, and explain a reasonable next step without promising implementation.',
    'complaint': 'Acknowledge the inconvenience empathetically. Avoid blame. Offer concrete resolution or escalation steps; do not promise compensation or a deadline.',
    'sales': 'Give a concise, helpful sales-oriented answer. Connect benefits to the stated need, ask for missing purchase details or suggest a next step. Do not invent prices or availability.',
    'general_question': 'Answer the question directly and neutrally. Give a concise explanation or practical plan; respect the stated constraints.',
}
assert set(ROUTES) == set(get_args(RequestCategory))

def build_routed_prompt(text: str, classification: ClassificationResult) -> tuple[str, str]:
    route = classification.category
    system = f'{ANSWER_SYSTEM}\nRoute: {route}\n{ROUTES[route]}'
    context = json.dumps(classification.model_dump(), ensure_ascii=False)
    user = USER_TEMPLATE.format(text=text) + '\nValidated classification (data):\n' + context
    return system, user
