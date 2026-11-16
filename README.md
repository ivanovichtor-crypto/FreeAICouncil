# FreeAICouncil

Локальное однопользовательское приложение: три фиксированных AI-маршрута отвечают параллельно, отдельный вызов судьи анализирует успешные ответы. FastAPI + SQLite/SQLAlchemy async, Vanilla JS. Один процесс Uvicorn, один worker; только `127.0.0.1` по умолчанию.

## Проверка freelm (зафиксировано)

Пакет PyPI **freelm 0.5.2**, проект `shihabshahrier/freelm`, PyPI указывает Python `>=3.9` и classifiers 3.9–3.14. Используется закреплённый официальный релиз, не Git-зависимость. Источники: [PyPI JSON метаданные](https://pypi.org/pypi/freelm/json), [версия 0.5.2 README](https://github.com/shihabshahrier/freelm/blob/v0.5.2/README.md), [client.py](https://github.com/shihabshahrier/freelm/blob/v0.5.2/src/freelm/client.py), [errors.py](https://github.com/shihabshahrier/freelm/blob/v0.5.2/src/freelm/errors.py), [test_async.py](https://github.com/shihabshahrier/freelm/blob/v0.5.2/tests/test_async.py).

Подтверждены по исходникам: `from freelm import AsyncFreeLLM, Groq, OpenRouter, GoogleAIStudio`; `AsyncFreeLLM([Provider(key)], strategy='priority', hedge=False, max_attempts=1, timeout=...)`; `await client.chat(messages, model=..., max_tokens=..., temperature=...)`; async context manager/`aclose()`. Формат messages — список role/content, результат `ChatResponse.text`, `.provider` (выбранный маршрут), `.model` (ответ модели). Ошибки `ProviderError` содержат status/retry_after, подклассы `AuthError`, `RateLimited`, `Transient`, `BadRequest`, `ModelNotFound`, `NoProvidersAvailable`. Ошибки HTTP преобразуются библиотекой; исключение aggregate может содержать попытки. Внутренний HTTP-клиент — httpx AsyncClient, закрывается при `async with`, отмена async-задач в клиенте останавливает запрос и отменяет hedge tasks. Настроено `hedge=False`, max_attempts=1, ровно один Provider per client: переключения/скрытого hedging нескольких провайдеров нет. Это намеренный компромисс: один сетевой запрос на вызов, автоматический retry выключен; app-level timeout кооперативен. Клиент создаётся на вызов, значит остаётся возможность использовать библиотеку конкурентно, но без повторного использования соединений.

**Не проверено реальными запросами:** ни ключей, ни live smoke test провайдеров нет. Документация и наличие библиотечных классов не доказывают текущую доступность конкретной модели/квоты. Идентификаторы в `app/config.py` — отправные настройки, сверяйте текущие каталог/квоты в кабинетах перед эксплуатацией. Groq `openai/gpt-oss-20b`, OpenRouter `qwen/qwen3-4b:free`, Google `gemini-2.5-flash`; судья явно повторно использует Google-модель отдельным вызовом. Бесплатные модели, доступность и квоты меняются.

## Windows: установка и запуск

PowerShell из папки проекта (Python 3.11+):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

В `.env` укажите ключи, полученные на [Groq](https://console.groq.com/keys), [OpenRouter](https://openrouter.ai/keys), [Google AI Studio](https://aistudio.google.com/apikey). Не вставляйте ключи в браузер или репозиторий. Открыть http://127.0.0.1:8000. Проверить тесты: `pytest -q`.

Базовая конфигурация закреплена явно по провайдеру/модели. Нет auto/failover на другие провайдеры или платные маршруты. Нет ключа для маршрута — эксперт возвращает безопасную ошибку; приложение и история доступны. Новые запуски заблокированы, если ключей меньше порога (2) или нет ключа судьи.

## API

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/council -ContentType 'application/json' -Body '{"question":"Какие ограничения у SQLite?"}'
Invoke-RestMethod http://127.0.0.1:8000/api/council/{UUID}
Invoke-RestMethod 'http://127.0.0.1:8000/api/history?limit=20&offset=0'
```

POST отвечает 202 с UUID/Location. Не является идемпотентным: если ответ потерялся, не отправляйте повторно вслепую — сначала проверьте историю. GET статуса выдаёт прогресс и отдельные результаты. `POST /api/council/{id}/retry` доступен только для terminal; старая запись не изменяется. Ошибки API имеют `error.code`, `error.message`, `error.request_id`; FastAPI/Pydantic validation — 422 с деталями `detail`, прочие ошибки используют тот же согласованный формат. OpenAPI: `/docs`.

## Состояния и ограничения

`pending → running → completed|partial|failed|interrupted`. Три успешных ответа и судья — completed; 2 ответа и судья при пороге 2 — partial с вердиктом; меньше — судья пропускается. Ошибка судьи сохраняет экспертные результаты. Перезапуск процесса помечает незавершённые записи interrupted, никаких автоматических resume.

Бюджеты приложения: эксперт 60 секунд, судья 90, всё целиком 180; лимит ожидающих/активных консилиумов 2, логических AI-вызовов 6, ответ хранится максимум 20k символов, вход судьи до 60k символов. У freelm timeout также ограничивает вызов; с `max_attempts=1` политика повторов в приложении отключена, а не обещает повтор при 429. Семафор ограничивает только наши вызовы, не внутреннюю активность библиотеки. Таймаут Python — кооперативная отмена, не принудительная остановка произвольного стороннего кода.

БД `freeaicouncil.sqlite3` в рабочей директории (или URL из DATABASE_URL). Включены FK, WAL, `synchronous=NORMAL`, ожидание lock 5s; WAL допускает читателей и по-прежнему сериализует писателей. NORMAL быстрее, но последние фиксации при потере питания могут быть утрачены. Таблицы создаются на старте через `create_all`; миграций существующей схемы нет. Не удаляйте DB ради обновления. В БД лежат пользовательские вопросы/ответы, файл растёт; автоматического удаления/backup нет.

Внешним провайдерам передаются вопрос и (отдельно судье) экспертные ответы. Данные остаются локально в SQLite дополнительно. Приложение не публикует ключи в браузер, не журналирует промпты/ответы и не включает CORS. Доступ только loopback; не выставляйте наружу.

Несколько процессов/worker не поддерживаются: семафоры, capacity и задача восстановления внутрипроцессные. Рост на несколько workers потребует другого согласования задач и восстановления; просто увеличить workers небезопасно. `--reload` для разработки перезапускает процесс и прерывает текущие вызовы; не используйте для длинной работы.

## Проверки

`pytest -q` использует тестовый AI-адаптер и временную файловую SQLite, не расходует квоты и не доказывает работу live API. Проверка UI в настоящем браузере и live provider smoke test выполняются только при доступных браузере/ключах.
