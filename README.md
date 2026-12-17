# FreeAICouncil

FreeAICouncil is a local, single-user application for comparing AI-generated answers through blind peer review and corrective synthesis. Its FastAPI backend runs **Protocol v2**: four equal logical participants generate independent answers, review other available answers, and use a locally evaluated result to select a synthesis model. SQLite retains questions, answers, reviews, selection evidence, and historical Protocol v1 sessions.

This is an experimental orchestration system, not a guarantee of correctness or model independence. Model output is not executed or tested by the application. Provider availability, free tiers, quotas, and model IDs must be verified separately.

> **Current operational caveats:** evidence catalogs are empty by default, and requests without evidenced model capacity and input estimation are blocked before dispatch. API readiness does not check these catalogs. The bundled browser UI still renders the legacy expert/Judge layout and does not display the Protocol v2 collective result. Use the JSON API or `/docs` to inspect the full result.

## Table of contents

- [Key features](#key-features)
- [How FreeAICouncil works](#how-freeaicouncil-works)
  - [Twelve directed reviews](#twelve-directed-reviews-what-is-actually-counted)
  - [Evaluation and winner selection](#evaluation-and-winner-selection)
  - [Corrective synthesis](#corrective-synthesis)
- [Architecture overview](#architecture-overview)
- [AI providers and routing](#ai-providers-and-routing)
  - [Model identity and usage provenance](#model-identity-and-usage-provenance)
- [Token budget management](#token-budget-management)
- [Reliability and persistence](#reliability-and-persistence)
  - [Schema migration and backups](#schema-migration-and-backups)
- [Technology stack and requirements](#technology-stack-and-requirements)
- [Installation](#installation)
- [Configuration](#configuration)
  - [Catalog JSON examples](#catalog-json-examples)
  - [Credentials versus readiness](#credentials-versus-readiness)
- [Running the application](#running-the-application)
- [Running tests](#running-tests)
- [API overview](#api-overview)
  - [Submit and poll a council with PowerShell](#submit-and-poll-a-council-with-powershell)
- [Project structure](#project-structure)
- [Limitations](#limitations)

## Key features

- Four concurrent independent generations, with ordered fallback routes per logical participant.
- Blind, shuffled review packages with separate opaque target references for each reviewer.
- Strict validation of individual reviews and preservation of valid objects from partially invalid packages.
- Local weighted scoring, identity-based independence checks, coverage reporting, and evidence-based tie handling.
- Corrective synthesis restricted to the selected winner's confirmed canonical model.
- Per-council token reservations, protected synthesis capacity, and per-route context checks.
- Immediate persistence of received generation answers; atomic review-package persistence; partial-result retention.
- Owned background tasks, cooperative cancellation, startup recovery, and versioned SQLite migrations with retained backups.
- Local history, polling, and explicit retry as a new council rather than replaying the old record.

## How FreeAICouncil works

1. **Acceptance:** `POST /api/council` validates a nonblank question of at most 8,000 characters, checks readiness and process capacity, and transactionally creates a Protocol v2 session and its child records.
2. **Independent generation:** four tasks receive the original question and their own system instructions, without competing answers. Each successful answer is saved on receipt, before waiting for other participants.
3. **Blind peer review:** participants with successful answers each review all available foreign answers in one JSON-array request. The server removes author metadata, randomizes order, and maps fresh opaque references back to real slots. A participant never receives its own answer in this round.
4. **Collective evaluation:** persisted evidence is reconciled through `reviews.evaluate()`. Missing or rejected votes are not replaced with zero.
5. **Corrective synthesis:** if a winner exists, eligible routes belonging to that participant are filtered to the winner's confirmed canonical identity. The final response is checked against that identity again.
6. **Finalization:** results and incomplete child states are settled without rerunning AI requests to repair a storage failure.

```mermaid
flowchart TD
    A[Accept question and create v2 records] --> B[Four parallel independent generations]
    B --> C[Persist each successful answer]
    C --> D[Up to four parallel blind review packages]
    D --> E[Validate objects and atomically persist each package]
    E --> F[Reconcile identities, scores and coverage]
    F --> G{Winner established?}
    G -- No --> H[Partial, or failed if no useful answers]
    G -- Yes --> I[Corrective synthesis by confirmed winner model]
    I --> J[Completed only if all required evidence and synthesis succeed]
    I --> K[Partial on missing evidence or synthesis failure]
    A -. Cancellation or process interruption .-> L[Interrupted; retain committed results]
```

### Twelve directed reviews: what is actually counted

Four participants imply `4 × 3 = 12` expected directed pairs. Acceptance creates **12 placeholder rows** in `peer_reviews`; these are not twelve completed reviews. On an uncomplicated full path there are four generation calls, four review-package calls (three objects each), and one synthesis call: **nine logical calls**, potentially more provider attempts due to fallback.

A valid full JSON response from every reviewer is still not sufficient for twelve **admissible independent** reviews. Fewer votes are usable when generation fails, a reviewer is unavailable, a package is invalid or incomplete, a target reference is duplicated or unknown, budgets/deadlines are exceeded, model identity is unknown, a reviewer matches a target's model, or multiple reviewers represent the same canonical model. Invalid/skipped pairs remain represented in storage with statuses and coverage information.

Review objects are validated separately. The whole package must first be parseable as a JSON array; malformed JSON is not repaired through another AI call. Duplicate references are rejected rather than resolved by arrival order. A package's valid reviews, invalid targets, metadata, and reconciliation are committed together, not one transaction per object. An extra unknown object can be ignored without invalidating otherwise complete expected targets.

### Evaluation and winner selection

Each `Review` has strict integer components in `0..100`, a nonblank rationale, and bounded error/recommendation strings. Additional fields, AI-supplied weights, and AI-supplied total scores are forbidden. The server computes:

`score = 0.40 × correctness + 0.25 × reasoning + 0.20 × completeness + 0.15 × instruction_adherence`

A candidate needs a successful answer, confirmed identity, no established model self-review disqualification, and at least two admissible independent votes. Three votes use their median; two use their arithmetic mean (the median of two). All correlated votes from the same canonical reviewer model to one target are rejected.

Ties require complete comparable `CapabilityRating` records for the tied actual models and the session task type. Methodology, scale, source, and `higher_is_better` must agree; only a unique best rating wins. Missing, incomparable, or equally best ratings yield `winner=None` and `unresolved_capability_tie`. Slot order is not a tie-breaker. Catalog evidence is supplied by the operator, not independently authenticated by the application. The current create API uses task type `general` and offers no task-type selector.

### Corrective synthesis

The winner receives the original question, available initial answers, admissible reviews, errors and recommendations, missing-pair information, scores, and coverage. Instructions require checking criticism, distinguishing supported and unsupported claims, correcting errors, integrating useful solutions, and identifying unresolved problems. Programming requests ask for coherent corrected code rather than a summary.

These are instructions to an external model, not proof of output quality. No user code is executed. A missing winner skips synthesis; no eligible route or a post-response identity mismatch prevents another model from silently becoming the winner. Such sessions retain earlier results and remain partial.

## Architecture overview

```mermaid
flowchart LR
    UI[Legacy browser UI / API client] --> API[FastAPI routes and lifespan]
    API --> TM[TaskManager: admission and owned councils]
    TM --> O[Protocol v2 Orchestrator]
    O --> P[Blind package builder and parser]
    O --> R[Pure review evaluation]
    O --> CA[CollectiveAI dispatcher]
    CA --> TB[Per-council TokenBudgetManager]
    CA --> AI[FreeLMClient: one concrete route per attempt]
    AI --> EXT[External AI providers]
    O --> STORE[Collective store and reconciliation]
    API --> STORE
    STORE --> DB[(SQLite / SQLAlchemy async)]
    API --> MIG[Startup migration and recovery]
    MIG --> DB
```

There is one execution architecture for new councils, not a v1/v2 runtime switch. Names such as `experts`, `judge`, and `judge_budget` remain in configuration/API compatibility surfaces; participant D reuses the former Judge routes without a special judging role. New generation answers are stored in `expert_responses`; new sessions do **not** write `judge_responses`.

## AI providers and routing

The project uses **FreeLM 0.5.2**, pinned in `requirements.txt`: [Official repository](https://github.com/shihabshahrier/freelm), [FreeLM v0.5.2 release](https://github.com/shihabshahrier/freelm/releases/tag/v0.5.2), and [PyPI package, version 0.5.2](https://pypi.org/project/freelm/0.5.2/).

Routes are currently defined in `Settings.experts` and `Settings.judge`, not configurable through a route editor or model-name environment variables.

| Logical participant | Primary route | Ordered fallback |
| --- | --- | --- |
| `groq_expert` | Groq `openai/gpt-oss-20b` | OpenRouter `google/gemma-4-31b-it:free` |
| `cloudflare_expert` | Cloudflare `@cf/openai/gpt-oss-120b` | Kilo `kilo-auto/free` |
| `zai_expert` | ZAI `glm-4.7-flash` | OpenRouter `google/gemma-4-26b-a4b-it:free` |
| `participant_d` | OpenRouter `google/gemma-4-31b-it:free` | Groq `openai/gpt-oss-120b` |

Groq uses GPT-OSS-20B and Cloudflare uses GPT-OSS-120B. They are distinct models in the same family; different model sizes do not by themselves guarantee independent reasoning or independent reviews.

Fallback changes the route, not the participant. Each concrete attempt is budgeted separately. FreeLM uses one provider per client, `strategy="priority"`, `hedge=False`, `max_attempts=1`, and a 60-second client timeout. The application tries subsequent eligible routes after failures; it does not implement an application-level Retry-After wait/retry loop. Rate limits, authentication errors, network timeouts, and provider failures are classified, but fallback does not guarantee recovery. Connections are scoped to a request rather than pooled across application calls.

### Model identity and usage provenance

In installed FreeLM 0.5.2, the base provider parser sets `ChatResponse.provider` from the selected adapter and `model` from provider JSON. This identifies a reported model, not independently verified canonical identity. The application reads `raw.model` and resolves exact `(provider, model)` pairs through `MODEL_IDENTITY_CATALOG`; it never infers identity by stripping prefixes or treating providers as different models.

FreeLM normalizes absent usage to zero-valued `Usage`. The adapter instead validates `raw.usage`, preserving missing fields as unknown and rejecting malformed, negative, boolean, or inconsistent values. Trusted usage is labeled `provider_response`; absent and invalid usage remain distinct. Opaque auto routes must not be catalogued as a fixed model without real evidence. Default routes can converge on the same model, including across providers; four slots do not guarantee four independent models.

## Token budget management

Every council gets a separate in-memory manager. An `asyncio.Lock` makes reservations atomic across concurrent calls. Total and stage limits count active reservations as well as settled usage. Generation and review cannot consume the protected synthesis reserve.

Each attempted route must have evidenced identity, context/output limits, and an estimation source. Before sending, the manager checks:

`estimated_input_tokens + reserved_output_tokens + safety_margin <= context_window`

Unknown capacity is rejected, not treated as infinite. The dispatcher uses UTF-8 byte length plus configured chat framing as its conservative input estimate; its safety depends on operator-supplied evidence for that route. Although the budget module accepts a tokenizer callable, the current dispatcher does not wire one from the catalog's `tokenizer` label. Questions and code are not silently shortened to fit.

Valid provider total usage settles actual consumption; otherwise a dispatched attempt consumes its full reservation. Proven pre-dispatch failures can release reservations. Double release/settlement is rejected; owned cleanup finalizes remaining reservations under cancellation. Actual reported usage can exceed a reservation: the manager records an overrun rather than hiding it. It cannot retroactively prevent provider-side consumption or guarantee a currency spending cap. Failed attempts and fallback may exhaust the remaining budget. Unsafe requests are not sent and report `context_budget_exceeded`; useful saved results remain partial.

## Reliability and persistence

- **States:** `pending → running → completed | partial | failed | interrupted`. Completed requires four successful answers, all twelve admissible reviews, an established winner, and successful synthesis by that model. Partial retains useful answers with an incomplete required stage; failed has no useful successful generation result; cancellation/process interruption produces interrupted.
- **Storage:** short SQLAlchemy async transactions, unique session/slot and directed-pair keys, foreign keys, score/status checks, and nullable incomplete scores. Successful answers and completed packages are protected against duplicate callbacks. Generation usage is persisted under `config_snapshot.usage_<slot>`; review/synthesis usage and a full budget ledger are not exposed as durable per-call accounting.
- **Failure boundaries:** answer saving and finalization have owned, bounded-attempt persistence mechanisms. Confirmed committed answers/packages can be recovered by a fresh read after an ambiguous close error. Storage failures do not trigger a fresh AI request to recreate an accepted answer. Permanent storage failure can still prevent finalization; it is logged/reported, not guaranteed away.
- **Concurrency:** one process-wide AI semaphore and bounded active council admission. SQLite uses foreign keys, requested WAL mode, `synchronous=NORMAL`, and a five-second lock wait. Writers remain serialized; NORMAL can lose recent commits after power loss.
- **Cancellation/shutdown:** TaskManager owns acceptance operations and council tasks. Shutdown closes admission, waits cooperatively, cancels remaining work, drains children and SQLite close tasks, settles unfinished sessions, and attempts both AI and engine cleanup. Cleanup errors remain visible. `SHUTDOWN_GRACE` is not a hard process deadline: safety-critical drains can outlast it or wait indefinitely for noncooperative work.
- **Restart recovery:** pending/running sessions become interrupted; unfinished child records are settled and saved review evidence is reconciled transactionally. Committed answers are retained. There is no automatic resume of AI work.

### Schema migration and backups

SQLite **schema version `1`** (`PRAGMA user_version`) supports session **protocol versions `1` and `2`**; these are different version numbers. Startup migrates a recognized unversioned legacy schema or initializes an empty database before accepting requests. Old questions, dates, statuses, answers, and `judge_responses` remain readable; historical sessions are not reinterpreted or executed as v2.

Before changing a file-backed schema, migration holds `BEGIN IMMEDIATE` and uses `sqlite3.Connection.backup()` to create a sibling `<database>.pre-v1-<uuid>.bak`, including committed WAL data. DDL, foreign-key validation, and the version stamp commit together; errors roll back the transaction. Backups are retained, never automatically removed. An unsupported newer/negative schema version blocks startup. Repeated startup at the supported version does not create another migration backup or revalidate the complete schema.

This is **pre-migration backup**, not scheduled backup. There is no automatic restore-from-backup command or down migration. Stop the application and preserve the current database and sidecars before any manual restoration; do not treat copying only an active main SQLite file as a consistent WAL backup.

## Technology stack and requirements

- Python **3.12** is the project's working baseline (audited environment: 3.12.10).
- FastAPI 0.115.6, Uvicorn 0.34.0, SQLAlchemy 2.0.36, aiosqlite 0.20.0.
- Pydantic 2.10.4, pydantic-settings 2.7.1, FreeLM **0.5.2**, HTTPX 0.28.1.
- pytest 8.3.4 and pytest-asyncio 0.25.0; plain HTML/CSS/JavaScript frontend.
- A writable local SQLite location with SQLite JSON functions (`json_set`/`json`), internet access for real providers, provider credentials where required, and evidenced model catalogs.

No Docker, Redis, Celery, external database server, or frontend build tool is required. Use **one Uvicorn worker**; admission, semaphores, budgets, task ownership, and recovery are process-local.

## Installation

From the repository root on Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env  # only if .env does not already exist
```

On Linux/macOS with Python 3.12 available:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
# Only if .env does not already exist:
cp .env.example .env
```

Never overwrite existing credentials blindly or commit `.env`. Installation commands follow the pinned requirements; they are not a claim that a clean installation was performed on every platform.

## Configuration

`Settings` loads `.env` relative to the working directory and accepts environment variables. Unknown names are ignored. Credentials stay server-side; questions, answers, and review/synthesis material are sent to external providers and also stored locally. Do not submit data you cannot share with those providers.

**The committed `.env.example` is incomplete and partly obsolete.** `GEMINI_API_KEY` is not a Settings field and Google AI Studio is not an active route. Add required current fields yourself; copying the template alone is insufficient for useful v2 execution.

| Variables | Defaults / meaning |
| --- | --- |
| `DATABASE_URL` | `sqlite+aiosqlite:///./freeaicouncil.sqlite3`; relative to the working directory; SQLite only |
| `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `ZAI_API_KEY` | Empty; enable corresponding routes |
| `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID` | Both required for Cloudflare |
| `KILO_API_KEY` | Optional; configured Kilo fallback is keyless |
| `MODEL_IDENTITY_CATALOG`, `MODEL_CAPABILITIES`, `CAPABILITY_RATINGS` | Empty JSON arrays by default; described below |
| `MAX_ACTIVE_COUNCILS`, `MAX_AI_CALLS` | `2`, `6` |
| `EXPERT_BUDGET`, `JUDGE_BUDGET`, `COUNCIL_BUDGET` | `60`, `90`, `180` seconds; per-generation/per-review, synthesis, overall; cleanup may exceed these cooperative deadlines |
| `SHUTDOWN_GRACE` | `10` seconds per cooperative shutdown phase, not a hard deadline |
| `TOKEN_BUDGET` | `200000` total tokens |
| `GENERATION_TOKEN_BUDGET`, `REVIEW_TOKEN_BUDGET`, `SYNTHESIS_TOKEN_BUDGET` | `60000`, `100000`, `80000`; stage maxima, not additive allocations |
| `SYNTHESIS_TOKEN_RESERVE`, `TOKEN_SAFETY_MARGIN` | `40000`, `128` |
| `GENERATION_OUTPUT_TOKENS`, `REVIEW_OUTPUT_TOKENS`, `SYNTHESIS_OUTPUT_TOKENS` | `512`, `2048`, `4096` per request |
| `HOST`, `PORT` | Settings defaults `127.0.0.1`, `8000`; not used to configure the Uvicorn CLI |
| `EXPERT_MIN_SUCCESS` | Legacy setting, default `2` (validated `2..3`); v2 API creates sessions with `min_success=2` and uses collective rules |
| `MAX_ANSWER_CHARS`, `MAX_JUDGE_CONTEXT_CHARS` | Legacy defaults `20000`, `60000`; not active v2 truncation limits |

The template omits Cloudflare/ZAI/Kilo settings, all evidence catalogs, token/output settings, timeouts, and legacy character limits. Route/model changes require code configuration, not arbitrary environment model names.

Catalog JSON entries use these exact fields; provide real verified values, not sample benchmark numbers:

- `MODEL_IDENTITY_CATALOG`: `provider`, `model`, `canonical_id`, `source`. Include requested fixed-route aliases needed for preflight and reported response aliases needed for identity resolution, only where justified.
- `MODEL_CAPABILITIES`: `canonical_model_id`, `context_window`, `max_output_tokens`, `source`, optional `tokenizer`, `estimation_source`, `framing_tokens`. Dispatch requires known limits and a nonblank estimation source; document the byte/framing bound evidence. Limits must cover each fallback independently.
- `CAPABILITY_RATINGS`: `canonical_id`, `task_type`, numeric `value`, boolean `higher_is_better`, `methodology`, `scale`, `source`, and `observed_on`. Optional except when needed to resolve a score tie. **Configuration limitation:** this model uses a strict Python `date`; an ISO date string fails Python-mapping validation. Settings decodes environment JSON to Python values, so nonempty rating JSON with a string date is not a working configuration path. Programmatic configuration needs an actual `datetime.date`; the environment-input mismatch is not fixed here.

### Catalog JSON examples

These JSON arrays illustrate structure only. **All values are demonstration placeholders, not facts about real models. Do not copy them into a working configuration without replacing the placeholders.** The `.invalid` URLs are deliberately nonfunctional.

`MODEL_IDENTITY_CATALOG`:

```json
[
  {
    "provider": "EXAMPLE_PROVIDER_NOT_REAL",
    "model": "EXAMPLE_MODEL_NOT_REAL",
    "canonical_id": "example/nonexistent-model",
    "source": "https://evidence.invalid/replace-with-identity-evidence"
  }
]
```

`MODEL_CAPABILITIES`:

```json
[
  {
    "canonical_model_id": "example/nonexistent-model",
    "context_window": "REPLACE_WITH_VERIFIED_INTEGER",
    "max_output_tokens": "REPLACE_WITH_VERIFIED_INTEGER",
    "source": "https://evidence.invalid/replace-with-limit-evidence",
    "tokenizer": null,
    "estimation_source": "https://evidence.invalid/replace-with-estimation-evidence",
    "framing_tokens": "REPLACE_WITH_VERIFIED_INTEGER"
  }
]
```

The quoted numeric placeholders are intentionally **not valid Settings values**: replace them with verified JSON integers, not strings. `context_window` and `max_output_tokens` must be positive, `max_output_tokens` cannot exceed `context_window`, and `framing_tokens` must be nonnegative. `tokenizer: null` makes no tokenizer claim. `source` must identify real evidence for identity or limits; `estimation_source` must identify a real basis for the input estimate and framing bound. Each fallback model needs its own confirmed identity and limit evidence; one route's evidence must not be assumed to cover another model. These examples do not configure `CAPABILITY_RATINGS` or bypass its strict-date limitation described above.

### Credentials versus readiness

`Settings.readiness()` requires an available configured route in at least **three of four slots**. Kilo counts as available without a key. With current routes, either Groq alone or OpenRouter alone satisfies this syntactic threshold (together with Kilo); no paid request is made to validate it. This is **not** enough for four independent successful models or synthesis. Full primary-route coverage requires Groq, Cloudflare token/account, ZAI, and OpenRouter credentials, plus evidence catalogs; even that does not prove availability or independence.

`GET /api/health` performs `SELECT 1` and reports `accepting` from startup state and this route check. It does not validate credentials, provider health, catalogs, quotas, independent identities, or remaining admission capacity. A healthy response can therefore precede failed councils; capacity is enforced separately at POST time.

## Running the application

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

On Linux/macOS use `.venv/bin/python` instead. Open `http://127.0.0.1:8000` for the legacy UI or `http://127.0.0.1:8000/docs` for the API. Startup may migrate the configured database and mark unfinished sessions interrupted; take that into account before starting an existing installation. Avoid `--reload` during councils because restarts interrupt work.

Keep loopback binding. There is no authentication, durable job queue, or multi-user isolation. Host validation accepts loopback names; write requests with an Origin header are allowed only from `http://127.0.0.1:8000` or `http://localhost:8000`. A different browser port can load the page but its writes will be rejected. `HOST`/`PORT` in `.env` do not update that allowlist or Uvicorn's CLI options.

## Running tests

Use the repository's isolated runner to avoid loading the local `.env`, including the module-level app:

```powershell
.\.venv\Scripts\python.exe tests/run_isolated.py -q
```

On Linux/macOS: `.venv/bin/python tests/run_isolated.py -q`. Tests use FakeAI/controlled provider responses and temporary SQLite databases; they do not establish live provider availability or real model output quality. `python -m pytest -q` is a conventional alternative but imports can load `.env`; use the isolated runner when that must not happen.

Tests cover full collective flow, parallel dispatch, blind packages, identity conflicts, ties, budgets, persistence ambiguity, cancellation, shutdown, and migration/history preservation. A test count is not a correctness guarantee. During the documentation audit, Python version, installed dependency consistency, and Uvicorn CLI availability were checked; no live AI call or production-database startup was performed.

## API overview

| Method and path | Behavior |
| --- | --- |
| `GET /` | Bundled legacy browser UI |
| `POST /api/council` | Body `{"question":"Explain SQLite WAL limitations"}`; returns `202`, session ID, status URL, and `Location` |
| `GET /api/council/{session_id}` | Current status, answers, identity fields, review batches, individual pairs, collective result, snapshot, warnings, and historical Judge if present |
| `POST /api/council/{session_id}/retry` | Terminal sessions only; new v2 session with the same question and `retry_of_session_id`; old record unchanged |
| `GET /api/history?limit=20&offset=0` | Paginated history; limit `1..100`, nonnegative offset |
| `GET /api/health` | Database probe plus limited admission-readiness information |
| `GET /docs`, `GET /openapi.json` | Interactive reference and generated schema |

New results retain legacy `experts` and nullable `judge` API fields; inspect `collective_result.final_text`, not `judge.text`, for a v2 synthesis. Collective database rows are returned as dictionaries; JSON-in-Text fields such as `aggregated_scores`, `review_coverage`, `tied_slots`, `errors`, and `recommendations` remain JSON strings inside the API response. Generation usage is in `config_snapshot` rather than `SlotOut` token fields.

POST is not idempotent. If its response is lost, inspect history before resubmitting. There is no public cancellation, streaming, resume, or delete endpoint. Capacity returns `429`; readiness/storage acceptance failures return `503`; retry of a nonterminal session returns `409`; unknown records return `404`. HTTP/validation errors use FastAPI's `detail` field, while security middleware and uncaught internal errors use `error` with a request ID. These are not one uniform error envelope.

The browser supports question submission, polling, paginated history, and retry. It shows participant answers and historical Judge content, but not v2 review coverage, selection evidence, or final synthesis. This is a known frontend/backend gap, not an alternate execution protocol.

### Submit and poll a council with PowerShell

Run against an already configured, running server. POST returns HTTP **202 Accepted**, with `session_id`, `status`, and a relative `status_url`; it does not return the completed answer. GET returns the council object directly, with a top-level `status` and a nullable `collective_result`.

```powershell
$response = Invoke-RestMethod `
  -Method Post `
  -Uri 'http://127.0.0.1:8000/api/council' `
  -ContentType 'application/json' `
  -Body '{"question":"Explain SQLite WAL limitations"}' `
  -ErrorAction Stop

$response

$terminal = @('completed', 'partial', 'failed', 'interrupted')
do {
    Start-Sleep -Seconds 2
    $council = Invoke-RestMethod `
      -Method Get `
      -Uri ("http://127.0.0.1:8000/api/council/{0}" -f $response.session_id) `
      -ErrorAction Stop
    $council.status
} until ($terminal -contains $council.status)

if ($council.collective_result -and $council.collective_result.final_text) {
    $council.collective_result.final_text
} else {
    $council | Select-Object status, phase, error_code, error_message, collective_result
}
```

A terminal state does not guarantee a final synthesis: partial, failed, or interrupted councils may have no `final_text`. Inspect the saved answers, reviews, and collective result when no final text is available. Polling stops on any terminal state; an HTTP error stops the example rather than silently resubmitting POST.

## Project structure

| Path | Responsibility |
| --- | --- |
| `app/main.py`, `app/schemas.py` | API, admission/task ownership, lifespan, startup recovery, response models |
| `app/config.py` | Fixed route chains, settings, identity/capability/rating catalogs |
| `app/orchestrator.py` | Sole v2 execution flow, deadlines, persistence ownership, finalization |
| `app/collective_ai.py`, `app/ai.py` | Budgeted concrete attempts, FreeLM integration, metadata and error classification |
| `app/budget.py` | Input estimates, atomic reservations, settlement, cancellation-safe accounting |
| `app/peer_review.py`, `app/reviews.py` | Blind packaging/parsing and pure evidence/selection rules |
| `app/collective_store.py`, `app/collective_reconcile.py` | Transactional writes and reevaluation of saved evidence |
| `app/db.py`, `app/collective_db.py` | Legacy/collective ORM models and cancellation-safe SQLite resource handling |
| `app/migrations.py` | Schema versioning, consistent pre-migration backup, transactional upgrade |
| `app/static/` | Bundled legacy HTML/CSS/JavaScript UI; no build step |
| `tests/`, `tests/run_isolated.py` | Regression tests, fakes, and environment-isolated test entry point |

## Limitations

- Local single-process use only. Multiple workers can conflict with recovery and process-local task ownership.
- Defaults are not an operational model catalog. Readiness does not mean a council can complete; setup requires evidence as well as credentials.
- Blindness removes server-supplied metadata, not identifying text a model may put in its own answer. Model judgments are untrusted external output; prompt instructions do not provide a security boundary or verified truth.
- Default models can overlap after fallback. Opaque routes can be unusable under strict capacity/identity requirements. Catalog sources and capability ratings require operator maintenance.
- The 512-token generation default may be insufficient for substantial code. Long questions/review/synthesis inputs can be rejected by context or stage budgets rather than truncated; synthesis reserve does not guarantee that its full input fits.
- Cancellation/timeouts are cooperative. Shutdown prioritizes draining SQLite work over a hard exit deadline. SQLite cancellation handling uses internal SQLAlchemy/aiosqlite integration details tied to pinned dependencies.
- Snapshots are not complete reproducibility manifests: they do not capture the full effective provider configuration, prompts, catalogs, ratings, or every stage's usage. Startup reconciliation uses current settings.
- Questions and responses are stored in plaintext SQLite; no encryption, retention policy, automatic deletion, or periodic backup is implemented. Backup files also contain user data.
- No live-provider, pricing, free-quota, cross-platform installation, or real-answer-quality guarantee is implied. The existing UI is not a complete Protocol v2 viewer.
