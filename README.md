# FreeAICouncil

FreeAICouncil is a local, single-user application for comparing AI-generated answers through blind peer review and corrective synthesis. Its FastAPI backend runs **Protocol v2**: four equal participants generate independent answers, review each other blindly, and use a locally evaluated result to select a synthesis model. SQLite stores questions, answers, reviews, selection evidence, and a journal of model calls.

The software is free to use. Model inference is not included: calls are billed or metered by Tooken Provider according to your Tooken account and its terms.

## Fixed participants and Tooken Provider

The provider, endpoint and model roster are built into the application. They are not user-configurable.

| Participant | Model | Fixed Model ID |
|---|---|---|
| Expert A | DeepSeek V4.1 Flash 1214 | `deepseek-v4.1-flash-1214` |
| Expert B | Claude Haiku 5.5 | `claude-haiku-5-5` |
| Expert C | GPT-6 Luna | `gpt-6-luna` |
| Expert D | GLM 5.3 | `glm-5.3` |

All four use one OpenAI-compatible Chat Completions gateway:

- Base URL: `https://tooken.club/v1`
- Endpoint: `POST /chat/completions`
- Authentication: `Authorization: Bearer <TOOKEN_API_KEY>`

There are no automatic, reserve, fallback or auto-selected models. Each slot can call only its pinned ID. The application never sends `auto`, `auto-cheap` or `auto-fast`.

## Quick Start

Requirements: Python 3.12, internet access, and a Tooken API key with access to the four models.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

Put the key in the single required setting:

```dotenv
TOOKEN_API_KEY=PASTE_YOUR_TOOKEN_API_KEY
```

From the project root, start the application with:

```bat
run.bat
```

The wrapper uses the directory containing `run.bat`, checks for `.venv\Scripts\python.exe`, and exits with a clear error if the environment is missing.

Open <http://127.0.0.1:8000/> and ask a question. No qualification CLI, model catalog, route selection, report import or separate provider key is needed. Startup does not make a paid request to test the key; the key is used when the first council calls the gateway. An absent key disables council creation with a clear readiness error. A key rejected by Tooken is reported on the model calls.

`.env` is ignored by Git. Never commit it or put the key in source, logs, browser data or database records.

## How a council runs

1. **Independent generation.** All four participants receive the same question in parallel through their own fixed model.
2. **Blind peer review.** Each successful participant receives the other available answers under package-local anonymous labels. Author identities and actual model metadata are not included. There are twelve directed pairs when four answers exist.
3. **Local evaluation.** Reviews contain four scores and a rationale. The application computes the weighted score itself, takes each candidate's median, rejects invalid, duplicate, self-review and correlated-model votes, and never invents missing scores.
4. **Winner and tie.** A unique highest median proceeds to synthesis. Equal highest exact scores remain multiple finalists; synthesis is skipped and the complete tied result is retained.
5. **Corrective synthesis.** Only the winning participant's pinned model performs synthesis. The result remains attached to that winner.
6. **Final status.** `completed` means the required evidence and synthesis completed; `partial` preserves useful results with missing evidence or a failed synthesis; `failed` has no useful generation; interruption produces `interrupted`.

If a participant is permanently unavailable, it is not replaced. Its error is recorded and the remaining participants continue as far as Protocol v2 permits. Three successful answers can still produce a winner and synthesis, normally with `partial` because the expected fourth participant's evidence is missing. If the winner becomes unavailable during synthesis, synthesis fails rather than moving to second place. The cohort snapshot always contains all four fixed slots; failed participants are not removed retroactively.

Results, reviews, scores, winner selection, synthesis text and the existing API fields remain compatible with the current frontend. A retry button creates a new council for the same question; it does not resume or modify the old one.

## Retries and errors

The dispatcher, not the HTTP transport, owns retry policy. One call to a model may make at most **three physical attempts**: the original request and up to two retries. Every attempt uses the **same Model ID**.

Temporary failures eligible for retry:

- HTTP `429`;
- HTTP `500`, `502`, `503` and `504`;
- timeouts while awaiting the response, including ambiguous cases where the request may have been processed;
- temporary connection and network failures.

The delay uses bounded exponential backoff with a small jitter. A valid `Retry-After` header is respected when its delay fits within the remaining stage deadline. Backoff occurs outside the global call semaphore so waiting does not occupy a slot needed by another participant. Cancellation interrupts backoff immediately.

Not retried:

- HTTP `400`, `401`, `402`, `403`, `404`, `422`;
- invalid JSON or an empty/invalid assistant response;
- a missing or rejected API key and unavailable model access;
- cancellation or an expired overall deadline;
- a storage error after a response was received;
- any failure after the successful answer was handed to persistence.

Retries never switch models. Once attempts are exhausted, the participant fails with the final classified error. Other participants continue independently. A failed generation or review does not cause a second logical council call to a model.

The HTTP client sends a non-streaming request containing `system` and `user` messages, the pinned model, `max_tokens`, `temperature: 0.2`, and `stream: false`. It records the returned model as metadata but does not compare display names to decide success or to reroute. The slot's pinned model is its logical identity.

Built-in per-request output caps are 4096 tokens for generation, peer review, and synthesis. They are upper bounds, shared by all four models, and can be overridden through the corresponding settings.

## Tokens, budgets and cost

`TokenBudgetManager` is per council and in-memory. It reserves tokens separately for generation, peer review and synthesis, protects a synthesis reserve, and counts every **physical** request attempt. A retry needs a fresh reservation. If the attempt returned valid provider usage, the actual reported total settles it. If usage is absent, invalid or unavailable after a possibly processed request, the full reserve is conservatively charged. A budget refusal stops the attempt before sending another request. Actual reported usage may exceed an estimate; that overrun is visible rather than hidden.

The pre-request estimate starts from `ceil(UTF-8 bytes / 2)`, then adds the requested output allowance and safety margin. This fallback is not a model tokenizer or a universal upper bound; no unverified per-model context limits are asserted. A rejected oversized or unsupported request remains a visible gateway error. Budget refusals distinguish stage (`stage_budget_exceeded`) and total (`total_budget_exceeded`) limits and retain safe numeric diagnostics on the attempt; `context_limit_exceeded` is reserved for a known model context limit.

For each physical attempt, SQLite stores the participant, stage (`generation`, `peer_review` or `synthesis`), requested model, attempt number, success/failure, HTTP status or error code, reported token counts, duration, dispatch/uncertainty state, returned model, provider response ID, and `finish_reason`. Safe content-shape diagnostics are stored as JSON. These fields are extracted before assistant-text validation, so an HTTP 200 response without usable text retains its available usage, refusal/reasoning presence, and content type without storing the content itself. If Tooken reports `platform.credits_consumed`, the raw nonnegative decimal and unit label `credits` are stored. Missing cost stays missing. Costs are never derived from tokens or assumed exchange rates.

`finish_reason: "length"` marks an answer truncated. A recognised non-length reason marks it complete; a missing or unrecognised reason leaves completeness unknown in the API and UI. Unknown usage is not recorded as zero: it remains uncertain and the reservation is settled conservatively.

The journal never stores API keys, authorization headers, complete prompts, response bodies or arbitrary upstream error text. A failure to write the journal, or to save an already received answer, is surfaced as an error and does **not** trigger another paid model request. First-successful-answer semantics and the existing cancellation-safe persistence rules remain in place.

## Storage

SQLite via SQLAlchemy remains the only datastore. `app/db.py` creates the current schema on a fresh database with `create_all` and registers all Protocol v2 tables before initialization. Re-running startup on the same database is supported. The schema includes:

- `council_sessions`, `expert_responses`, historical `judge_responses`;
- `review_batches`, `peer_reviews`, `collective_results`;
- `model_call_attempts` for the per-request audit journal.

There is no migration path or backup machinery for the superseded provider architecture: existing project databases were empty, and old qualification records are not retained. Startup adds only the diagnostic columns introduced for finish reasons and safe response metadata, preserving existing rows and repeating safely. Existing nonempty databases are not rewritten. No user database file is deleted automatically.

Concurrency remains bounded by active-council admission and a process-wide AI-call semaphore. One shared `httpx.AsyncClient` and connection pool serve all participants; it is closed by application lifespan shutdown. Shutdown closes admission, cancels and drains owners, finalizes unfinished sessions as `interrupted`, and then closes the client and SQLite engine.

## API overview

| Method and path | Behavior |
|---|---|
| `GET /` | Bundled browser UI |
| `POST /api/council` | Accept a question and return `202` with a session ID/status URL |
| `GET /api/council/{session_id}` | Status, answers, review batches/pairs, result, attempts, warnings |
| `POST /api/council/{session_id}/retry` | Create a new council for the same question from a terminal council |
| `GET /api/history` | Paginated history |
| `GET /api/readiness` | Whether one key is configured, plus the fixed four-member cohort |
| `GET /api/health` | Database and admission health |

The attempt journal is returned in the council payload as `attempts`. Generation usage also remains in `config_snapshot.usage_<slot>` for compatibility. There is no public cancel, streaming, resume or delete endpoint.

The browser UI shows readiness, four fixed participants, answers and returned model metadata, review coverage, scores, winner, synthesis, real errors and retry attempts. It does not require qualification or provider configuration. Historical Protocol v1 rendering remains available for archived records.

## Project structure

| Path | Responsibility |
|---|---|
| `app/ai.py` | Shared Tooken HTTP client, exact request format, response/usage/cost parsing, classified errors |
| `app/collective_ai.py` | Pinned dispatch, bounded same-model retries, per-attempt budget/journal, winner binding |
| `app/config.py` | Gateway URL, four fixed IDs, single secret, operational settings and readiness |
| `app/cohort.py` | Immutable four-member session snapshot |
| `app/orchestrator.py` | Protocol v2 stages, timeouts, cancellation-safe persistence, finalization |
| `app/budget.py` | Per-council token reservations and cleanup |
| `app/reviews.py`, `peer_review.py` | Pure blind-package and scoring rules |
| `app/collective_db.py`, `collective_store.py` | SQLite models and transactional storage |
| `app/main.py`, `schemas.py` | FastAPI application, lifespan, admission and API shapes |
| `app/static/` | Bundled browser frontend |

## Tests

The suites use fake AI or mock HTTP and never consume real Tooken tokens:

```powershell
.\.venv\Scripts\python.exe tests/run_isolated.py -q
node --test tests/test_frontend.js
```

The isolated Python runner avoids loading a local `.env`. Coverage includes the exact Tooken request, response and usage parsing, status classification, retry limits/model pinning, cancellation during backoff, separate attempt budgets, journaling after success/failure, full four-participant Protocol v2, three successful participants, blind reviews, median/tie behavior, synthesis winner binding, missing-key admission, SQLite initialization, first-success-wins, concurrency and shutdown.

No automated test establishes live Tooken availability, account access to all four IDs, individual model limits or actual gateway billing. Those depend on the configured Tooken account. Startup likewise does not probe them.

## Limitations

This is an experimental orchestration tool, not a guarantee of correctness or model independence. Model output is not executed or tested here. Four model names do not prove independent reasoning. A gateway can be unavailable, alter returned labels, or apply account-specific rate and billing limits; the application records those outcomes without substituting a different model.

## License

See [LICENSE](LICENSE).
