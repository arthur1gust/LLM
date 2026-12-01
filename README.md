# LLM — Day 1

Базовый pipeline: текст → LLM → JSON (summary, key_points, response).

## Запуск (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Заполните OPENAI_API_KEY в .env. Модель настраивается через OPENAI_MODEL.
API оплачивается отдельно от ChatGPT. Не публикуйте .env в Git.

```powershell
python main.py --output results.json
python main.py --text "Как работает REST API?"
python main.py --file input.txt
python -m unittest discover -s tests -v
```

Без аргументов обрабатываются три примера из examples/texts.json.
Тесты используют FakeClient, не требуют ключа и не обращаются к API.
JSON mode обеспечивает формат JSON, а минимальные проверки в main.py проверяют поля.
Полная Pydantic-валидация, routing, retry/fallback — последующие этапы.
