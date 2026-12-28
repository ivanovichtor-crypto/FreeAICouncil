# FreeAICouncil

FreeAICouncil is a local, single-user application for comparing AI-generated answers through blind peer review and corrective synthesis. Its FastAPI backend runs **Protocol v2**: three or four equal logical participants generate independent answers, review other available answers, and use a locally evaluated result to select a synthesis model. SQLite retains questions, answers, reviews, selection evidence, and historical Protocol v1 sessions.

This is an experimental orchestration system, not a guarantee of correctness or model independence. Model output is not executed or tested by the application. Provider availability, free tiers, quotas, and model IDs must be verified separately.

> **Current operational caveats:** evidence catalogs are empty by default, no production route is qualified, and requests without evidenced route capacity, live-verified identity matching the current configuration fingerprint, and input calibration are blocked at admission and dispatch. API readiness requires route-keyed evidence, current fingerprints, and distinct canonical assignments; public council creation requires at least three distinct qualified participants out of four logical slots. A 3/4 cohort carries a reduced-diversity warning; fewer than three are rejected before creating a council. The browser UI shows readiness, active and excluded slots, Protocol v2 coverage and results, while retaining historical Protocol v1 rendering.

## Quick Start

This walkthrough goes from a clean checkout to a first council answer with Windows PowerShell. On Linux/macOS use the equivalents in [Installation](#installation). Run every command from the repository root. You need Python 3.12, internet access and free API access at three providers.

A fresh checkout is not ready to run a council. FreeAICouncil starts only when at least three of its four participants have a checked route to a distinct model. Below you configure three participants, run the built-in qualification check for each route, import its results, start the application and ask your first question.

> **These steps make real provider requests.** Qualification probes and council questions are sent to external providers and may consume free-tier quota or incur charges. The example uses three providers; run the probes only if that is acceptable for your accounts. The automated test suite makes no live calls.

### 1. Get the project

Clone the repository and enter its directory:

```powershell
git clone https://github.com/ivanovichtor-crypto/FreeAICouncil.git
cd FreeAICouncil
```

Without Git, download the ZIP from the repository page, extract it, and open a terminal in that folder.

### 2. Install dependencies

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Create `.env` and add three API keys

```powershell
Copy-Item .env.example .env
notepad .env
```

The template lists the supported settings with their defaults; keep those defaults for this walkthrough. `.env` is ignored by Git: never commit it. For this walkthrough, put your keys for three providers into these three lines (get them from each provider's API-keys page):

```dotenv
GROQ_API_KEY=PASTE_YOUR_GROQ_API_KEY
ZAI_API_KEY=PASTE_YOUR_ZAI_API_KEY
OPENROUTER_API_KEY=PASTE_YOUR_OPENROUTER_API_KEY
```

These keys make three of the four built-in participants usable:

| Participant | Route used here | Credential |
| --- | --- | --- |
| `groq_expert` | `groq` — `openai/gpt-oss-20b` | `GROQ_API_KEY` |
| `zai_expert` | `zai` — `glm-4.7-flash` | `ZAI_API_KEY` |
| `participant_d` | `openrouter` — `google/gemma-4-31b-it:free` | `OPENROUTER_API_KEY` |

Participants, providers, models and fallback order are fixed in `app/config.py`; no `.env` variable changes a model name. The fourth participant, `cloudflare_expert`, needs a Cloudflare API token and account id. Without it a council runs with 3 of 4 participants and shows a reduced-diversity warning; this is allowed. See [Getting to 4/4](#getting-to-44) if you want all four.

### 4. Declare the three routes and qualify them

Two JSON values in `.env` tell FreeAICouncil what it needs to know about each route:

- `MODEL_IDENTITY_CATALOG` maps each provider/model pair to a `canonical_id`. Routes with the same `canonical_id` are treated as the same model and cannot count as independent participants, so the three entries below use three different values. `source` is the provider documentation that confirms the model id.
- `MODEL_ROUTE_CAPABILITIES` records the route's `context_window` and `max_output_tokens` (the largest single answer the model can return). The output limit must cover the largest stage request, 4096 tokens with the default settings.

In `.env`, replace the two empty `[]` values of `MODEL_IDENTITY_CATALOG` and `MODEL_ROUTE_CAPABILITIES` with the following. Keep the outer single quotes; the JSON inside uses double quotes.

```dotenv
MODEL_IDENTITY_CATALOG='[
  {"provider": "groq", "model": "openai/gpt-oss-20b", "canonical_id": "groq/openai/gpt-oss-20b", "source": "https://console.groq.com/docs/model/openai/gpt-oss-20b"},
  {"provider": "zai", "model": "glm-4.7-flash", "canonical_id": "zai/glm-4.7-flash", "source": "https://docs.z.ai/guides/llm/glm-4.7"},
  {"provider": "openrouter", "model": "google/gemma-4-31b-it:free", "canonical_id": "openrouter/google/gemma-4-31b-it:free", "source": "https://openrouter.ai/google/gemma-4-31b-it:free"}
]'

MODEL_ROUTE_CAPABILITIES='[
  {"provider": "groq", "model": "openai/gpt-oss-20b", "context_window": 131072, "max_output_tokens": 65536, "source": "https://console.groq.com/docs/model/openai/gpt-oss-20b"},
  {"provider": "zai", "model": "glm-4.7-flash", "context_window": 200000, "max_output_tokens": 128000, "source": "https://docs.z.ai/guides/llm/glm-4.7"},
  {"provider": "openrouter", "model": "google/gemma-4-31b-it:free", "context_window": 262144, "max_output_tokens": 32768, "source": "https://openrouter.ai/google/gemma-4-31b-it:free"}
]'
```

The limits above are the values published by the providers in those pages when this walkthrough was written; re-check them before relying on the configuration. Do not add `reported_identities` or `input_calibration` to these entries by hand: the next steps produce them.

Check that the configuration loads and see the current state. This command makes no network requests:

```powershell
.\.venv\Scripts\python.exe -m app.qualification list
```

All three routes initially report `"qualified": false`; that is expected. Now run the qualification probe for each route. A probe sends three short synthetic requests to that one route and saves a report under `qualification-reports/`:

```powershell
.\.venv\Scripts\python.exe -m app.qualification probe --route groq/openai/gpt-oss-20b --live --output qualification-reports\groq.json
.\.venv\Scripts\python.exe -m app.qualification probe --route zai/glm-4.7-flash --live --output qualification-reports\zai.json
.\.venv\Scripts\python.exe -m app.qualification probe --route openrouter/google/gemma-4-31b-it:free --live --output qualification-reports\openrouter.json
```

Without `--live` the command refuses to send anything; `dry-run` shows what a probe would do without network access. A successful probe prints `"result": "pending_manual_review"`. If it prints `incomplete` or `invalid`, read the report: `identity.reasons`, `usage.status`, `calibration.status` and `fingerprint_valid` say what failed. For example, if the provider reports a model id that is not in `MODEL_IDENTITY_CATALOG`, add that exact provider/model pair with the same `canonical_id` and repeat the probe for that route. If you change the application version or a route entry after importing, repeat the probe and import so the saved evidence matches the current configuration.

> **Verification scope:** this walkthrough was exercised only with simulated probe responses, not with live provider accounts. The example configuration, the probe/import mechanism and the resulting 3/4 readiness were checked with that simulation. Real provider availability, returned model ids, limits and quotas were not verified by running the steps below and remain your responsibility.

### 5. Import the three reports

```powershell
.\.venv\Scripts\python.exe -m app.qualification import qualification-reports\groq.json
.\.venv\Scripts\python.exe -m app.qualification import qualification-reports\zai.json
.\.venv\Scripts\python.exe -m app.qualification import qualification-reports\openrouter.json
```

Each command prints the proposed change and asks `Apply these changes? [y/N]:`. Type `y` and press Enter (or add `--apply` to skip the question). Import updates only `reported_identities` and `input_calibration` for that route in `MODEL_ROUTE_CAPABILITIES`; keys, limits, sources and every other setting stay as they are. It does not activate anything by itself.

Check the result:

```powershell
.\.venv\Scripts\python.exe -m app.qualification list
```

The readiness section should now show `"admission_ready": true` and three `assignments`. Three participants are ready; the fourth slot is still excluded.

### 6. Start the application

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Keep that window open and visit <http://127.0.0.1:8000>. The application reads `.env` at startup, so if it was already running while you imported reports, restart it. Do not use `--reload` while a council is running: a restart interrupts it.

The readiness panel should show `Состав: 3/4`, the three active participants, the excluded `cloudflare_expert` and the reduced-diversity warning. The button «Запустить консилиум» is now enabled. If it is disabled, the panel shows the reason and a short instruction for fixing it (the same data is available from `GET /api/readiness`).

### 7. Ask your first question

Type a question in «Ваш вопрос», for example `Explain in plain language why SQLite WAL mode still allows only one writer at a time.`, and click «Запустить консилиум». The page polls the council and then shows the saved result: the participants' answers, their reviews and coverage, the scores, the winner and the final synthesis. With the default settings the overall time limit is 180 seconds; a run can finish sooner or end as `partial` if a provider fails. See [How to read the results](#how-to-read-the-results).

### Getting to 4/4

Optional: to make all four participants ready, add `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID`, add a `MODEL_IDENTITY_CATALOG` entry and a `MODEL_ROUTE_CAPABILITIES` entry for the fixed `cloudflare` route `@cf/openai/gpt-oss-120b` using the limits published at <https://developers.cloudflare.com/workers-ai/models/gpt-oss-120b/>, then probe and import it with `--route cloudflare/@cf/openai/gpt-oss-120b`. The `kilo-auto/free` fallback is a dynamic route: it is listed as excluded and never counts toward readiness.

## How to read the results

The browser shows a saved council; the same fields are returned by `GET /api/council/{session_id}`.

**Council status** (`status`):

| Status | What it means |
| --- | --- |
| `pending`, `running` | The council has been accepted and is still working. Answers and reviews can appear before it finishes. |
| `completed` | Every required stage succeeded: all admitted participants answered, every expected review pair has an admissible review, and the unique winner's corrective synthesis was saved. A fully evidenced exact tie is also `completed`: it lists finalists and skips synthesis. |
| `partial` | Useful results were saved, but at least one required stage is missing, failed, rejected or was cancelled. A partial result may still include a final synthesis if a winner could be established from the available reviews; it can also have answers and no final text. Missing votes are never counted as zero. Check coverage and error details. |
| `failed` | No usable participant answer was produced. |
| `interrupted` | The server stopped or the work was cancelled. Already saved answers remain. |

`completed` means the procedure gathered the evidence it requires; it does not mean the answer is correct. Model judgments are untrusted external output.

**Review coverage.** For N admitted participants the council expects N × (N − 1) directed reviews: 6 for a 3/4 council and 12 for a 4/4 council. «Принято рецензий: X из Y» counts only reviews that were accepted. «Без допустимой рецензии (пар)» lists missing pairs, and «Отклонено записей» lists submitted records that did not count, with a reason such as `self_review_model` (the reviewer is the same model as the target), `duplicate_reviewer_model` (the same reviewer model voted more than once on one target), `unknown_identity`, `duplicate_pair`, `invalid_pair` or `missing_answer`. A review counts only when both answers exist, both model identities are confirmed, the reviewer is not the target's model, and the reviewer model contributes one vote per target. Each candidate's row shows its score and coverage as accepted votes / expected votes. Fewer than two admissible votes leaves that candidate without a score.

**Winner selection.** Each review scores 0–100 as `0.40 × correctness + 0.25 × reasoning + 0.20 × completeness + 0.15 × instruction_adherence`; the weights are fixed by the server. A candidate needs a successful answer, a confirmed model identity, no established model self-review disqualification, and at least two admissible independent votes. Its score is the median of its votes (the mean of two). The highest score wins; a unique winner produces the final synthesis, which is shown as «Итоговый синтез» and stored in `collective_result.final_text`. If the top scores are exactly equal, no unique winner is chosen: all tied leaders are shown as finalists and synthesis is skipped. If no candidate has enough admissible votes, the result says the winner was not chosen for insufficient coverage. Slot order is never a tie-breaker, and capability ratings do not affect scoring, winner selection or ties.

## Table of contents

- [Quick Start](#quick-start)
  - [Getting to 4/4](#getting-to-44)
- [How to read the results](#how-to-read-the-results)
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
- [Route qualification evidence CLI (Stage 6.8)](#route-qualification-evidence-cli-stage-68)
- [Running tests](#running-tests)
- [API overview](#api-overview)
  - [Submit and poll a council with PowerShell](#submit-and-poll-a-council-with-powershell)
- [Project structure](#project-structure)
- [Limitations](#limitations)
- [License](#license)

## Key features

- Three or four concurrent independent generations within one council, one per admitted logical participant, with ordered fallback routes per participant.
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
2. **Independent generation:** three or four tasks, one per admitted participant, receive the original question and their own system instructions, without competing answers. Each successful answer is saved on receipt, before waiting for other participants.
3. **Blind peer review:** participants with successful answers each review all available foreign answers in one JSON-array request. The server removes author metadata, randomizes order, and maps fresh opaque references back to real slots. A participant never receives its own answer in this round.
4. **Collective evaluation:** persisted evidence is reconciled through `reviews.evaluate()`. Missing or rejected votes are not replaced with zero.
5. **Corrective synthesis:** if a winner exists, eligible routes belonging to that participant are filtered to the winner's confirmed canonical identity. The final response is checked against that identity again.
6. **Finalization:** results and incomplete child states are settled without rerunning AI requests to repair a storage failure.

```mermaid
flowchart TD
    A[Accept question and create v2 records] --> B[Three or four parallel independent generations]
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

The persisted admission cohort determines `N × (N − 1)` expected directed pairs: **12 for 4/4**, **6 for 3/4**. Acceptance creates exactly that many placeholder rows in `peer_reviews`, not completed reviews. On an uncomplicated full path there are N generation calls, N review-package calls (N − 1 objects each), and one synthesis call: **nine logical calls for 4/4, seven for 3/4**, potentially more provider attempts due to fallback. Excluded slots create no child records or reservations. An active participant failure never shrinks the saved cohort or its review denominator.

A valid full JSON response from every reviewer is still not sufficient for twelve **admissible independent** reviews. Fewer votes are usable when generation fails, a reviewer is unavailable, a package is invalid or incomplete, a target reference is duplicated or unknown, budgets/deadlines are exceeded, model identity is unknown, a reviewer matches a target's model, or multiple reviewers represent the same canonical model. Invalid/skipped pairs remain represented in storage with statuses and coverage information.

Review objects are validated separately. The whole package must first be parseable as a JSON array; malformed JSON is not repaired through another AI call. Duplicate references are rejected rather than resolved by arrival order. A package's valid reviews, invalid targets, metadata, and reconciliation are committed together, not one transaction per object. An extra unknown object can be ignored without invalidating otherwise complete expected targets.

### Evaluation and winner selection

Each `Review` has strict integer components in `0..100`, a nonblank rationale, and bounded error/recommendation strings. Additional fields, AI-supplied weights, and AI-supplied total scores are forbidden. The server computes:

`score = 0.40 × correctness + 0.25 × reasoning + 0.20 × completeness + 0.15 × instruction_adherence`

A candidate needs a successful answer, confirmed identity, no established model self-review disqualification, and at least two admissible independent votes. Three votes use their median; two use their arithmetic mean (the median of two). All correlated votes from the same canonical reviewer model to one target are rejected.

Scores use exact `Fraction` arithmetic. Equal maximum median scores yield `winner=None`, `multiple_finalists`, and all tied leaders; no synthesis is requested and slot order is not a tie-breaker. Complete evidence permits completed status; incomplete evidence remains partial. `CapabilityRating` remains available for compatibility but does not resolve current ties; historical selection reasons are preserved. Catalog evidence is supplied by the operator, not independently authenticated by the application. The current create API uses task type `general` and offers no task-type selector.

### Corrective synthesis

The winner receives the original question, available initial answers, admissible reviews, errors and recommendations, missing-pair information, scores, and coverage. Instructions require checking criticism, distinguishing supported and unsupported claims, correcting errors, integrating useful solutions, and identifying unresolved problems. Programming requests ask for coherent corrected code rather than a summary.

These are instructions to an external model, not proof of output quality. No user code is executed. A missing winner skips synthesis; no eligible route or a post-response identity mismatch prevents another model from silently becoming the winner. Such sessions retain earlier results and remain partial.

## Architecture overview

```mermaid
flowchart LR
    UI[Browser UI / API client] --> API[FastAPI routes and lifespan]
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

Fallback changes the route, not the participant. Each concrete attempt is budgeted separately. `FreeLMClient` is a low-level transport adapter only, not an authorized council-dispatch API; application orchestration must call `CollectiveAI.generate`, which enforces qualification, explicit participant binding, synthesis-winner and output-capacity checks before transport. FreeLM uses one provider per client, `strategy="priority"`, `hedge=False`, `max_attempts=1`, and a 60-second client timeout. Fixed routes construct each provider with discovery explicitly disabled and only the exact configured model pinned, so no live `/models` GET or discovery wait can run before the chat POST. The application tries subsequent eligible routes after failures; it does not implement an application-level Retry-After wait/retry loop. Rate limits, authentication errors, network timeouts, and provider failures are classified, but fallback does not guarantee recovery. Connections are scoped to a request rather than pooled across application calls. The intended `Orchestrator -> CollectiveAI -> FreeLMClient -> FreeLM` transport boundary is additionally guarded by a recursive static application-source test that rejects direct, aliased-import, method-alias, `getattr`, re-exported and indirect `.generate` transport calls; this is a checked-in codebase architecture invariant, not a Python security sandbox or a runtime capability restriction.

### Model identity and usage provenance

In installed FreeLM 0.5.2, the base provider parser sets `ChatResponse.provider` from the selected adapter and `model` from provider JSON. This identifies a reported model, not independently verified canonical identity. The application reads `raw.model` and resolves exact `(provider, model)` pairs through `MODEL_IDENTITY_CATALOG`; it never infers identity by stripping prefixes or treating providers as different models.

FreeLM normalizes absent usage to zero-valued `Usage`. The adapter instead validates `raw.usage`, preserving missing fields as unknown and rejecting malformed, negative, boolean, or inconsistent values. Trusted usage is labeled `provider_response`; absent and invalid usage remain distinct. Opaque auto routes must not be catalogued as a fixed model without real evidence. Default routes can converge on the same model, including across providers; four slots do not guarantee four independent models.

## Token budget management

Every council gets a separate in-memory manager. An `asyncio.Lock` makes reservations atomic across concurrent calls. Total and stage limits count active reservations as well as settled usage. Generation and review cannot consume the protected synthesis reserve.

Before any provider call, dispatch preflights each route against the same full qualification predicate as readiness, the participant's explicit identity and immutable selected canonical assignment snapshot, and stage output capacity (`max_output_tokens >= requested_output_tokens`); unqualified routes are skipped and exhausted eligibility reports `route_evidence_unavailable`. Every v2 dispatch requires an explicit `participant`; synthesis also requires an explicit `winner` matching that participant's selected canonical identity, while unexpected winner arguments on generation/review are rejected before any provider call. A qualified attempt must have evidenced identity, current matching configuration fingerprint and probe-suite metadata, route-keyed context/output limits, and valid current input calibration evidence. The manager then checks:

`estimated_input_tokens + reserved_output_tokens + safety_margin <= context_window`

Unknown capacity is rejected, not treated as infinite. The dispatcher uses UTF-8 byte length plus the route's evidenced input calibration allowance as its conservative input estimate; its safety depends on operator-supplied evidence for that route. Although the budget module accepts a tokenizer callable, the current dispatcher does not wire one from configuration. Questions and code are not silently shortened to fit.

Valid provider total usage settles actual consumption; otherwise a dispatched attempt consumes its full reservation. Dispatched status is observed at the actual chat HTTP request boundary, so provider discovery or preparation failures before the chat POST can release reservations. Double release/settlement is rejected; owned cleanup finalizes remaining reservations under cancellation. Actual reported usage can exceed a reservation: the manager records an overrun rather than hiding it. It cannot retroactively prevent provider-side consumption or guarantee a currency spending cap. Failed attempts and fallback may exhaust the remaining budget. Unsafe requests are not sent and report `context_budget_exceeded`; useful saved results remain partial.

## Reliability and persistence

- **States:** `pending → running → completed | partial | failed | interrupted`. Completed requires every admitted answer and all N × (N − 1) admissible reviews, plus successful synthesis by the unique winner. An exact unresolved tie preserves `multiple_finalists` and skips synthesis; complete evidence still permits completed status. Partial retains useful answers with an incomplete required stage; failed has no useful successful generation result; cancellation/process interruption produces interrupted.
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
- Node.js for the standalone JavaScript UI test; no npm packages or frontend build step are required.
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

`.env.example` lists every setting that is meant to be configured through the environment, with its default value; copying it to `.env` gives a valid configuration, but no route qualifies until evidence is added (see [Quick Start](#quick-start)). Participants, routes, models, prompt formats and admission rules are defined in Python in `app/config.py` and cannot be set from `.env`.

| Variables | Defaults / meaning |
| --- | --- |
| `DATABASE_URL` | `sqlite+aiosqlite:///./freeaicouncil.sqlite3`; relative to the working directory; SQLite only |
| `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `ZAI_API_KEY` | Empty; enable corresponding routes |
| `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID` | Both required for Cloudflare |
| `KILO_API_KEY` | Optional; configured Kilo fallback is keyless and dynamic, and never counts toward readiness |
| `MODEL_IDENTITY_CATALOG`, `MODEL_ROUTE_CAPABILITIES` | JSON arrays, empty by default (`[]`); described below |
| `MAX_ACTIVE_COUNCILS`, `MAX_AI_CALLS` | `2`, `6` |
| `EXPERT_BUDGET`, `JUDGE_BUDGET`, `COUNCIL_BUDGET` | `60`, `90`, `180` seconds; per-generation/per-review, synthesis, overall; cleanup may exceed these cooperative deadlines |
| `SHUTDOWN_GRACE` | `10` seconds per cooperative shutdown phase, not a hard deadline |
| `TOKEN_BUDGET` | `200000` total tokens |
| `GENERATION_TOKEN_BUDGET`, `REVIEW_TOKEN_BUDGET`, `SYNTHESIS_TOKEN_BUDGET` | `60000`, `100000`, `80000`; stage maxima, not additive allocations |
| `SYNTHESIS_TOKEN_RESERVE`, `TOKEN_SAFETY_MARGIN` | `40000`, `128` |
| `GENERATION_OUTPUT_TOKENS`, `REVIEW_OUTPUT_TOKENS`, `SYNTHESIS_OUTPUT_TOKENS` | `512`, `2048`, `4096` per request |

Deliberately not in the template: `GEMINI_API_KEY` is not a `Settings` field and Google AI Studio is not a route; `MODEL_CAPABILITIES` is a legacy field whose non-empty value is rejected; `EXPERT_MIN_SUCCESS`, `MAX_ANSWER_CHARS`, `MAX_JUDGE_CONTEXT_CHARS`, `HOST` and `PORT` still exist on `Settings` for compatibility but do not control v2 councils or the Uvicorn CLI; `CAPABILITY_RATINGS` cannot be configured from `.env` at all (see below). Route/model changes require code configuration, not arbitrary environment model names.

Catalog JSON entries use these exact fields; provide real verified values, not sample benchmark numbers:

- `MODEL_IDENTITY_CATALOG`: `provider`, `model`, `canonical_id`, `source`. Include requested fixed-route aliases needed for preflight and reported response aliases needed for identity resolution, only where justified.
- `MODEL_ROUTE_CAPABILITIES`: strict route-keyed entries identified by exact `(provider, model)`, containing `provider`, `model`, optional positive `context_window` and `max_output_tokens` (`max_output_tokens <= context_window` when both are supplied), nonblank `source`, optional `reported_identities`, and optional `input_calibration`. Partial entries may load for diagnostics but are never dispatchable. Keys must identify configured fixed routes; unknown or dynamic routes (including Kilo) are rejected.
  - `reported_identities`: entries with `provider`, `model`, `evidence_kind` (`documented`, `historical_local_observation`, or `live_verified`), nonblank `source`, and conditional `observed_at`, `configuration_fingerprint`, `probe_suite_version` metadata (historical observations require `observed_at`; live-verified evidence requires all three). Aliases must be unique within a route and every alias must resolve through `MODEL_IDENTITY_CATALOG` to the same `canonical_id` as the requested route. Only route-scoped `live_verified` evidence whose `configuration_fingerprint` equals the current derived fingerprint and whose `probe_suite_version` equals the current probe-suite version contributes to qualification; documented/historical entries and stale fingerprints are never promoted.
  - `input_calibration`: `allowance_tokens` (nonnegative integer with no default), `source`, `observed_at`, `configuration_fingerprint`, and `probe_suite_version`. Its fingerprint and probe-suite version must equal the current values for the requested route; missing or stale calibration leaves the route incomplete and non-dispatchable.
- Legacy `MODEL_CAPABILITIES`: only an empty value is accepted. Non-empty legacy configuration fails validation with an actionable error and must be migrated to route-keyed `MODEL_ROUTE_CAPABILITIES`.
- `CAPABILITY_RATINGS`: **do not set this in `.env`.** It is not a supported environment configuration path: the field `observed_on` is a strict Python `date`, while Settings decodes environment JSON to plain values, so a date string fails validation. The field exists only as optional compatibility data for programmatic use (`Settings(capability_ratings=...)` with real `datetime.date` values) and is empty by default. Current evaluation does not use ratings for scoring, winner selection or tie resolution, so nothing is missing from a working configuration.

### Catalog JSON examples

These JSON arrays illustrate structure only. **All values are demonstration placeholders, not facts about real models. Do not copy them into a working configuration without replacing the placeholders.** For a complete configuration using real fixed routes and provider documentation, see the [Quick Start](#quick-start).

`MODEL_IDENTITY_CATALOG`:

```json
[
  {
    "provider": "EXAMPLE_PROVIDER_NOT_REAL",
    "model": "EXAMPLE_MODEL_NOT_REAL",
    "canonical_id": "example/nonexistent-model",
    "source": "REPLACE_WITH_IDENTITY_EVIDENCE"
  }
]
```

`MODEL_ROUTE_CAPABILITIES`:

```json
[
  {
    "provider": "EXAMPLE_PROVIDER_NOT_REAL",
    "model": "EXAMPLE_MODEL_NOT_REAL",
    "context_window": "REPLACE_WITH_VERIFIED_INTEGER",
    "max_output_tokens": "REPLACE_WITH_VERIFIED_INTEGER",
    "source": "REPLACE_WITH_LIMIT_EVIDENCE",
    "reported_identities": [
      {
        "provider": "EXAMPLE_PROVIDER_NOT_REAL",
        "model": "EXAMPLE_REPORTED_MODEL_NOT_REAL",
        "evidence_kind": "live_verified",
        "source": "REPLACE_WITH_LIVE_IDENTITY_EVIDENCE",
        "observed_at": "REPLACE_WITH_OBSERVED_ISO_TIMESTAMP",
        "configuration_fingerprint": "REPLACE_WITH_QUALIFICATION_CONFIGURATION_FINGERPRINT",
        "probe_suite_version": "REPLACE_WITH_PROBE_SUITE_VERSION"
      }
    ],
    "input_calibration": {
      "allowance_tokens": "REPLACE_WITH_VERIFIED_INTEGER",
      "source": "REPLACE_WITH_CALIBRATION_EVIDENCE",
      "observed_at": "REPLACE_WITH_OBSERVED_ISO_TIMESTAMP",
      "configuration_fingerprint": "REPLACE_WITH_QUALIFICATION_CONFIGURATION_FINGERPRINT",
      "probe_suite_version": "REPLACE_WITH_PROBE_SUITE_VERSION"
    }
  }
]
```

The quoted placeholders are intentionally **not valid Settings values**: replace numeric placeholders with verified JSON integers and timestamp/provenance placeholders with real evidence, never invented values. `context_window` and `max_output_tokens` must be positive and `max_output_tokens` cannot exceed `context_window`; both are optional only so partial diagnostic entries can load. An entry qualifies only with confirmed requested route identity, complete limits, at least one route-scoped `live_verified` alias mapping to that same `canonical_id` whose fingerprint equals the current derived route configuration fingerprint, matching current probe-suite version on both identity and calibration evidence, valid current `input_calibration`, and `max_output_tokens` covering the maximum configured stage output (currently 4096 tokens). Partial entries and missing, mismatched or stale evidence never qualify. Each route key is an exact `(provider, model)` pair; evidence for one route never covers another route or a canonical model ID. Unknown keys and dynamic routes such as Kilo are rejected. `reported_identities` and `input_calibration` are normally not written by hand: the qualification `probe` writes them into a report and `import` applies them.

`configuration_fingerprint` is the SHA-256 digest of canonical JSON derived by `app.fingerprint.derive_configuration_fingerprint` (or `Settings.configuration_fingerprint_for(route)`). Its non-secret inputs include the exact requested provider and model, route parameters (credential selector names, `keyless`, `dynamic`), provider adapter identity and contract version, installed FreeLM version, application request/message format and sampling parameters, prompt-format contract version, qualification probe-suite version, and an `implementation_contract_digest`. The implementation digest is a second deterministic SHA-256 over canonical JSON entries pairing deterministic module identifiers with SHA-256 hashes of normalized source text. It covers the complete source of `app.fingerprint`, `app.ai`, `app.peer_review`, `app.reviews`, `app.qualification.models`, `app.qualification.probe_suite` and `app.qualification.runner`; the selected `app.config` route/identity/capability validation definitions `NonBlank`, `_parse_timestamp`, `ModelRoute`, `ModelIdentityEntry`, `ModelSlot`, `ReportedIdentityEvidence`, `InputCalibrationEvidence`, `ModelRouteCapabilities`, and `Settings._catalog_identity`, `Settings.confirmed_canonical_id`, `Settings.route_capability_for`, `Settings.configuration_fingerprint_for`, `Settings.collective_participants`, `Settings.experts`, and `Settings.judge`; only the AST-selected prompt-construction and dispatch regions of `app.orchestrator` (`EXPERT_SYSTEM`, `generation_system`, `Orchestrator._run`, `Orchestrator._synthesis_input`) and the AST-selected `app.budget` slices `BudgetError`, `InputEstimate`, `estimate_input`, `evidence`, and `integer`; the installed FreeLM loader packages `freelm` and `freelm.providers`; the relevant FreeLM request/routing runtime closure `freelm._types`, `freelm.client`, `freelm._engine`, `freelm.discovery`, `freelm._state`, `freelm._version`, `freelm.errors`, `freelm.strategy`, `freelm._backoff`, `freelm._ratelimit`, `freelm._breaker`, `freelm._cache`, `freelm.registry`, `freelm._keys`, and `freelm.providers.base`; and the selected provider adapter module resolved from the adapter class's actual defining module (for example `freelm.providers.groq` or `freelm.providers.openrouter`). Source paths are resolved from imported modules' `__file__`; absolute paths and module-source values are not included, only deterministic module identifiers and source hashes. Every derivation rereads current source bytes, normalizes line endings (`CRLF`/`CR`/`LF` produce the same hash), and computes SHA-256 from the normalized content; filesystem stat metadata is never treated as proof that source is unchanged. AST/profile and digest caches are bounded and keyed only by newly calculated content digests. Every included full-source Python module is parsed with `ast.parse` after decoding and line-ending normalization, and missing, unresolvable, unreadable, non-`.py`, undecodable, syntactically invalid, or invalid AST source fails closed with `FingerprintUnavailable`. AST selectors must resolve exactly one definition at each expected scope; missing, malformed, ambiguous, duplicate parent, or duplicate terminal definitions fail closed instead of selecting the first match. Assignment bindings are extracted recursively from `Name`, `Tuple`, `List`, and `Starred` targets (including nested destructuring), and any same-scope assignment or definition that shadows a selected terminal or parent class name fails closed; lexical scope boundaries are preserved. Request message roles are never stripped or normalized: only exact validated `system`/`user` strings of the required two-message shape are accepted, blank, whitespace-padded, non-string, unsupported, or wrong-count roles fail closed before dispatch, and both the fingerprint payload and emitted request messages derive from the same validated role strings. No API key, credential, user question, generated answer, or other arbitrary runtime data is hashed or included in the digest. Credential values and secrets are never inputs. Runtime `MODEL_IDENTITY_CATALOG` canonical/source values, `MODEL_ROUTE_CAPABILITIES` values and evidence text, and other configured evidence are configuration/runtime-evidence identity, not implementation source, and are intentionally excluded from this implementation fingerprint; reports handle them through fixed provenance labels and semantic validation instead. Changing a covered implementation, provider, model, route parameter, adapter, request role or contract, prompt contract, probe-suite version, or installed FreeLM version changes the derived fingerprint and invalidates evidence recorded for the previous configuration; a nonblank fingerprint string alone never qualifies. Because complete source is hashed for the listed shared modules, harmless edits inside them (comments, docstrings, formatting, added lines, unrelated helpers or methods, unrelated package exports, defaults or unused code) also trigger requalification; changes in `app.orchestrator` outside the selected source regions, unrelated application configuration or secrets, unrelated documentation or frontend files, other FreeLM provider modules, or credential values do not. Digest scope is the route-qualification contract: request construction; response metadata and usage interpretation; the selected provider adapter and relevant FreeLM routing, model discovery, candidate selection, error classification, and rate-limit behavior; prompt input shapes used for calibration; and identity/capability validation. It is not a general persistence, UI, or recovery integrity fingerprint: `app.collective_store` and `app.collective_reconcile` changes are protected by protocol regression tests rather than route qualification fingerprints, unless a specifically selected function directly changes the provider request or response contract. The manual version labels (`FINGERPRINT_SCHEMA_VERSION`, `PROVIDER_ADAPTER_CONTRACT_VERSION`, `FREELM_REQUEST_FORMAT_VERSION`, `PROMPT_FORMAT_CONTRACT_VERSION`, and `QUALIFICATION_PROBE_SUITE_VERSION`) remain semantic markers and must be bumped when payload semantics, probe protocol/evidence expectations, or a semantic contract changes without a covered source change; they are not the only stale-evidence protection. There is no arbitrary calendar expiry: fingerprints detect local non-secret configuration and covered implementation changes, not silent provider-side changes, alias/deployment changes, quota changes, or credential/account changes that leave local configuration unchanged. Re-probe when provider behavior may have changed; mandatory freshness limited by `observed_at` provenance is not a guarantee against provider-side drift.

### Credentials versus readiness

`Settings.readiness_status()` computes structured 3/4 potential admission and 4/4 complete readiness from qualified fixed routes: provider credentials available, confirmed requested route identity, complete route-keyed limits, at least one route-scoped `live_verified` reported alias mapping to the same `canonical_id` with the current fingerprint and probe-suite version, valid current input calibration evidence, and `max_output_tokens >= maximum configured stage output`. Dynamic Kilo routes are excluded and never contribute to readiness. Assigned slots must receive distinct canonical IDs; insufficient credentials, insufficient route evidence, and canonical identity collisions produce distinct failure reasons. Public council creation (`Settings.readiness()`, `POST /api/council`, and health `accepting`) admits 4/4 or 3/4 distinct qualified identities. `GET /api/readiness` exposes the current cohort; POST recomputes authoritative admission. Duplicate canonical identities do not add independence. A versioned immutable `config_snapshot.cohort` records participants, exact routes, canonical bindings and excluded reasons in the existing JSON field; no schema migration is needed. Recovery uses this saved cohort rather than current route configuration. Qualification still runs before each dispatch, and fallback cannot change the admitted identity. Historical sessions without a cohort retain the legacy four-participant interpretation.

Dispatch applies the same full qualification predicate before every concrete attempt, additionally requires `max_output_tokens >= requested_output_tokens` for that stage, and binds the participant to its selected canonical identity assignment. A dispatch owner freezes an immutable in-memory snapshot of selected assignments when constructed, so mutable settings/catalog changes cannot reassign a participant to a different canonical identity between stages; qualification is still rechecked against current evidence before every attempt. After semaphore acquisition and after any potentially blocking budget operation, dispatch revalidates participant and winner binding, current fingerprint/probe-suite evidence, stage output capacity, and fresh route capabilities/calibration, uses those fresh values for input estimation and reservation, and releases any stale reservation before aborting or retrying. Unqualified, dynamic, stale, undersized or mismatched routes are skipped before any provider call; valid fallback is limited to fully qualified routes carrying the participant's selected canonical identity. When no qualified route remains, dispatch returns `route_evidence_unavailable`, distinct from `context_budget_exceeded`. No live provider call validates these records; catalogs are empty by default, so no production route qualifies until operator evidence is supplied. Actual response identity enforcement remains a separate response-time check and preflight qualification does not prove current provider behavior.

`GET /api/health` performs `SELECT 1` and reports `accepting` from startup state and this readiness check. It does not verify live provider availability, quotas, live response aliases, or remaining admission capacity. A healthy response can therefore precede failed councils; capacity is enforced separately at POST time.

## Running the application

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

On Linux/macOS use `.venv/bin/python` instead. Open `http://127.0.0.1:8000` for the browser UI or `http://127.0.0.1:8000/docs` for the API. Startup may migrate the configured database and mark unfinished sessions interrupted; take that into account before starting an existing installation. Avoid `--reload` during councils because restarts interrupt work.

Keep loopback binding. There is no authentication, durable job queue, or multi-user isolation. Host validation accepts loopback names; write requests with an Origin header are allowed only from `http://127.0.0.1:8000` or `http://localhost:8000`. A different browser port can load the page but its writes will be rejected. `HOST`/`PORT` in `.env` do not update that allowlist or Uvicorn's CLI options.

## Route qualification evidence CLI (Stage 6.8)

`python -m app.qualification` is an administrative diagnostics tool, outside the FastAPI, orchestrator, cohort and database lifecycle. It gathers reproducible evidence for **one configured fixed route**. It never activates a route, writes SQLite/council history, reads questions/answers, or makes routes qualified automatically. `list`, `dry-run`, `probe` and `schema` never edit `.env` or `Settings`, and the CLI never uses `.env` as a report destination or copies its contents into report output. The Stage 6.9 `import` command is the only configuration-writing path: it validates a successful Stage 6.8 report against the current configuration, prints an old/new preview, and updates only the allowed `reported_identities` and `input_calibration` fields of the report route's `MODEL_ROUTE_CAPABILITIES` entry after explicit confirmation (`y`/`yes`) or `--apply`. Runtime `Settings` loading follows the normal [configuration behavior](#configuration). The route inventory is read from the existing `Settings.experts` / `Settings.judge` configuration shown in [AI providers and routing](#ai-providers-and-routing); there is no second route table. Dynamic routes such as Kilo Auto are shown as excluded and cannot be selected or probed. The Stage 6.8 hardening passes replace path-based report publication with Windows handle-relative operations, add semantic and cross-field report validation, bind actual probe-suite, model-validation and runner dependency source into the fingerprint, and prevent arbitrary capability and identity provenance strings from reaching reports or CLI output.

The mode `list` and `dry-run` make **no network requests**. `probe` requires the explicit `--live` flag, selects exactly one fixed route, sends the versioned synthetic suite and never runs an automatic full-inventory sweep or fallback. A live probe makes external requests and may consume free-tier quota or incur provider charges; review the provider account first. No live provider call is made by the test suite.

Windows CMD examples from the repository root:

```cmd
.\.venv\Scripts\python.exe -m app.qualification list
.\.venv\Scripts\python.exe -m app.qualification dry-run --provider groq --model openai/gpt-oss-20b --output qualification-reports\groq-gpt-oss-20b.json
.\.venv\Scripts\python.exe -m app.qualification probe --provider groq --model openai/gpt-oss-20b --live --output qualification-reports\groq-gpt-oss-20b.json
.\.venv\Scripts\python.exe -m app.qualification import qualification-reports\groq-gpt-oss-20b.json
.\.venv\Scripts\python.exe -m app.qualification import qualification-reports\groq-gpt-oss-20b.json --apply
.\.venv\Scripts\python.exe -m app.qualification schema
```

`--route provider/model` is an equivalent selection form (for example `--route groq/openai/gpt-oss-20b`); using `--route` together with `--provider`/`--model` is rejected, and repeated options or flags are rejected deterministically instead of using the last value. `probe` without `--live` exits before creating a provider client. Every report destination is confined to `qualification-reports/` under the current working directory. Relative and absolute paths inside that directory are accepted; traversal (`..`), drive-relative or UNC/device paths, alternate-separator escapes, non-`.json` names, reserved names, protected project targets (for example `.env`, `app/*.py`, `tests/*.py`, SQLite/WAL/SHM and `.bak` files) and symlink/junction escapes are rejected before any provider client is created. `--overwrite` never bypasses these checks. Before a provider request, preflight creates a same-directory temporary file through held Windows directory handles, writes and flushes it, and removes it before returning. On 64-bit Windows, report preparation and publication open the current working directory, `qualification-reports/`, and any nested destination directory as handle-relative directory chains with reparse-point rejection and no delete sharing; target existence and type are inspected relative to the held parent handle. Temporary files are created in that same directory, written and flushed through the handle, and cleaned up by handle if unpublished. An existing output file is never overwritten unless `--overwrite` is supplied explicitly; atomic no-clobber and atomic replacement use handle-relative rename, with replacement allowed only for a verified regular destination in the held parent. Junction, symlink, directory, or non-disk target redirections fail closed, ancestor or parent renames are blocked while handles are held, concurrent overwrite attempts are handled, and an interrupted publication that already renamed the temporary file does not delete the published report. The default output is `qualification-reports\<provider>--<safe-model>.json` (ignored by Git). Windows path components are rejected before native calls when they exceed 255 UTF-16 code units (including supplementary characters and 16-bit length wraparound), and the rename buffer is sized from the declared `FILE_RENAME_INFORMATION` ABI with a `RootDirectory`-relative destination. Report publication trusts the destination directory and the identity/privilege of the process holding its handles; it does not protect against another actor with unrestricted write or rename authority inside that same directory, and it performs no post-rename pathname checks. File symlink-specific tests require host symlink privileges (Windows may deny creation with privilege error 1314); junction and reparse-point behavior remains covered where those host facilities exist. The write path fails closed on non-Windows or non-64-bit platforms instead of falling back to path-based replacement. The `schema` mode prints the closed JSON schema and loads no settings.

| Mode | Network | Behavior |
| --- | --- | --- |
| `list` | none | Shows fixed routes, slot membership, current qualification reasons, excluded dynamic routes, and current readiness summary. No credentials or secret values are printed. |
| `dry-run` | none | Shows the selected route, planned probes, current fingerprint, request contract, probe suite version and planned output destination after validating its confinement. |
| `probe --live` | external, explicit | Sends the synthetic suite to one fixed route with output cap 32 tokens, writes a report even when individual diagnostic probes fail, and warns about quota/cost. |
| `import [REPORT] [--apply] [--config PATH]` | none | Validates one successful report against current configuration, previews concrete old/new values on stderr, asks for `y`/`yes` unless `--apply` is given, and atomically updates only `reported_identities` and `input_calibration` for that route in `.env` (or `--config`). Prints structured JSON to stdout and leaves configuration unchanged without confirmation. |
| `schema` | none | Prints the strict report JSON schema (`schema_version` 2). |

### Probe suite, identity, usage and calibration

- **Suite:** `qualification-probe-suite.v1` is bound into `app.fingerprint` through the full normalized source content of `app.qualification.probe_suite`, `app.qualification.models` and `app.qualification.runner`, plus the AST-selected `app.budget` helper slices including `estimate_input`. Changing prompts, `OUTPUT_CAP_TOKENS`, probe cases, descriptions, fixed provenance labels, shared derivation helpers, or request parameters changes the implementation digest even without changing only the manual version label. Three deterministic synthetic cases with stable IDs (`minimal_text`, `medium_text`, `larger_text`) use fixed prompts, no user data/history and `max_tokens=32`. `app.qualification.probe_suite` is the single authoritative definition used by both the runner and report validation; a measured or pending report must carry exactly these suite cases in order with fixed content and output limits, while incomplete diagnostic reports remain valid when their derivation and summary fields are consistent. The suite uses the existing pinned `FreeLMClient` adapter with discovery disabled and no fallback.
- **Identity:** Each response records requested provider/model, observed response provider, raw provider JSON model, resolved canonical ID, verification reasons, HTTP/provider status, latency, finish reason and the safe response-length indicator (`response_chars`) where the adapter exposes them; full response text is never retained. Positive identity requires the response provider/model to resolve through `MODEL_IDENTITY_CATALOG` to the same canonical ID as the requested route, and the requested route itself must be catalogued. Missing raw model/provider, an unknown alias, a canonical mismatch or a contradictory response never counts as verified evidence. Provider-reported provider/model/canonical/other values are retained only when they match configured route/catalog evidence or sanitized allowlisted labels; unrecognized values are recorded as `null` with a safe reason. Configured `ModelIdentityEntry.source` text and arbitrary `response_metadata` source values are never persisted: verified identity uses the fixed generated label `identity_source: "configured_identity_catalog"`, unverified identity uses only `null`, `"provider_response"`, or `"unknown"`, and `manual_import.reported_identity.source` uses the fixed generated label `Stage 6.8 live qualification probe report`. These labels preserve confirmed versus unconfirmed diagnostic distinctions without treating operator-supplied text as trusted provenance.
- **Usage:** `prompt_tokens`, `completion_tokens` and `total_tokens` retain `null` when missing; missing usage is `unavailable`, malformed or negative usage is `invalid`, inconsistent totals are `invalid`, and partial valid usage is `partial`. `UsageReport` enforces legal source/status/token/reason combinations: `complete` requires `source="provider_response"`, all three nonnegative integer counts, `total_tokens == prompt_tokens + completion_tokens`, and no reasons; `partial` requires provider provenance and at least one missing count; `unavailable` requires the `unavailable` source, all counts null and diagnostic reasons; `invalid` requires diagnostic reasons and cannot declare contradictory complete provider usage. Full valid usage is therefore never accepted from an invalid source. Only typed, documented usage-detail allowlist fields are retained under `usage.additional_fields` (`prompt_tokens_details`: `cached_tokens`, `audio_tokens`; `completion_tokens_details`: `audio_tokens`, `reasoning_tokens`, `accepted_prediction_tokens`, `rejected_prediction_tokens`, as nonnegative integers); arbitrary provider strings/objects, credentials, headers, cookies, tokens, passwords, API keys and unknown usage metadata are dropped, and nothing is synthesized. Missing usage is never converted to zero overhead.
- **Calibration:** Local estimates use the production `app.budget.estimate_input` with `framing_tokens=0` and source `Stage 6.8 local UTF-8 byte estimate; route calibration allowance excluded`. For every case the report records exact synthetic `system`/`prompt`, UTF-8 byte counts, local estimate, observed prompt tokens, difference, status and a safe reason. A valid calibration requires exactly the three expected case IDs in order, every probe `completed`, verified identity for every probe, a valid positive prompt token count, complete valid usage from `provider_response` for every probe, one consistent canonical identity across every probe, and a stable fingerprint. Measurement and calibration logic independently rechecks usage provenance and canonical consistency as defense in depth. Report validation shares the same authoritative suite and derivation helpers and recomputes every measurement's case ID, synthetic byte counts, local estimate, observed prompt tokens, difference, status and reason, plus the calibration valid count, case count, status, allowance and fixed source label, from the report probes, fingerprint validity and identity evidence. Coherent multi-field forgeries, all-measured reports marked insufficient, altered measurements or allowance, changed suite version/count/order/content, and arbitrary source labels are rejected; legitimate incomplete diagnostic reports with consistent derivations remain valid. Missing, partial, negative, inconsistent, failed, contradictory, mixed-canonical or fingerprint-changing data remains diagnostic-only: calibration status is non-success, `allowance_tokens`/`source` stay `null`, no positive `manual_import.input_calibration` is emitted, `result` cannot claim full valid calibration, never a substituted zero allowance, and empty measurement sets are handled without calling `max()`.
- **Fingerprint:** The current route configuration fingerprint is derived by `app.fingerprint` before and after probing. If it changes or becomes unavailable, `fingerprint_valid` is false, calibration is invalid and the report result is `invalid`. Credential values are not fingerprint inputs and are never written to the report.
- **Capabilities:** Capability values and provenance are tracked separately per field with provenance values `documented`, `configured_operator_evidence`, `measured` and `unknown`. Values already present in `MODEL_ROUTE_CAPABILITIES` are preserved with conservative per-field `configured_operator_evidence` provenance because their unstructured operator `source` cannot prove provider documentation; absent fields remain `null` with `unknown` provenance. The arbitrary `ModelRouteCapabilities.source` text is never copied into report JSON, schema output or CLI output, including when an operator source contains a fake Authorization header, Bearer token, API key or password; only the fixed allowlisted provenance label (or null when no configured capability entry exists) is recorded, and the same label is used in `manual_import.capability_source`. Provenance is looked up only for the exact `(provider, model)` route and is never inherited from another route. The probe never promotes configured values to `documented` or `measured` and never records a capability from one successful 32-token probe. The schema supports all four provenance values for explicit future evidence, while `proves_chat_completion_at_cap` records only the 32-token completion observation and `proves_max_output=false`, `max_output_tokens_not_inferred=true` prevents treating it as proof of either limit. Report validation enforces provenance consistency: absent values require `unknown` per-field provenance; every present value requires non-`unknown` provenance matching `evidence_kind`; a known `evidence_kind` requires at least one present value and `source == evidence_kind`; fully unknown evidence allows `source` to be `null` or `"unknown"` with no values; the `unknown` tuple must exactly match absent fields; and `manual_import.capability_source` must match the capability source.
- **Provider error diagnostics:** Probe records keep only allowlisted error codes, nonnegative HTTP status codes and safe reason labels. Provider error bodies/messages, headers, cookies, arbitrary finish reasons and unknown exception attributes are not copied into reports, CLI output, tracebacks or logs; unknown finish reasons map to `other` and unknown error codes to `provider_error`.

### Report format and manual import boundary

The report is a closed, strict Pydantic JSON schema (`schema_version: 2`, additional properties forbidden). Strict validation rejects implicit type coercion (for example a JSON string `"5"` is not accepted as integer `5` or a boolean as an integer) while genuine JSON reports with ISO timestamps and arrays for tuple fields remain valid; non-finite floats are rejected. Schema version 2 is retained; semantic hardening is enforced without a contract version change. Cross-field validation rejects contradictory combinations across result, identity, usage, calibration, capabilities and manual-import evidence, including complete usage with an invalid source, individually verified probes carrying different canonical IDs, empty probes without the required empty-observation reason, invalid fingerprints without fingerprint-mismatch calibration, inconsistent capability probe counts or max tokens, and previews that contradict the report. It also enforces the canonical fixed probe-suite version, count, order, descriptions, system/prompt content and output limits; recomputes calibration measurements and summaries from probe evidence; restricts generated identity/calibration/capability source labels; and checks capability provenance consistency. These checks establish structural and semantic consistency only: reports are not cryptographically signed, generated source labels are allowlist labels rather than attestations of external provider documentation, and genuine observed provider truth remains external evidence. It contains the route, fingerprint before/after, implementation contract versions, identity/usage/calibration/capability evidence, per-field capability provenance, safe per-case probe diagnostics (`response_chars`, allowlisted finish reasons/error codes and HTTP/provider status), `manual_import` preview and `activation: "not_performed"`. It contains no API keys, Authorization headers, `.env` values, user questions, council history, full response bodies or arbitrary provider metadata. Error bodies/messages are not copied into the report; only classification codes, status codes and safe reason labels are retained.

Abbreviated illustrative example (fake values; the real file includes all three probes and full synthetic prompts):

```json
{
  "schema_version": 2,
  "probe_suite_version": "qualification-probe-suite.v1",
  "created_at": "2026-01-02T03:04:05Z",
  "route": {"provider": "groq", "model": "openai/gpt-oss-20b"},
  "fingerprint": "<64-hex-current-fingerprint>",
  "fingerprint_after": "<64-hex-current-fingerprint>",
  "fingerprint_valid": true,
  "identity": {
    "requested_provider": "groq",
    "requested_model": "openai/gpt-oss-20b",
    "response_provider": "groq",
    "raw_model": "openai/gpt-oss-20b",
    "canonical_model_id": "canonical/example",
    "verified": true,
    "raw_model_matches_requested": true,
    "identity_source": "configured_identity_catalog",
    "reasons": []
  },
  "usage": {"status": "complete", "cases_with_prompt_usage": 3, "cases_with_complete_usage": 3, "total_cases": 3},
  "calibration": {
    "status": "measured",
    "allowance_tokens": 7,
    "source": "Stage 6.8 empirical max(provider prompt_tokens - local UTF-8 byte estimate); not a mathematical upper bound",
    "observed_at": "2026-01-02T03:04:05Z",
    "configuration_fingerprint": "<64-hex-current-fingerprint>",
    "probe_suite_version": "qualification-probe-suite.v1",
    "measurements": ["...one per synthetic case with safe status/reason..."]
  },
  "capabilities": {
    "context_window": null,
    "max_output_tokens": null,
    "source": null,
    "evidence_kind": "unknown",
    "context_window_provenance": "unknown",
    "max_output_tokens_provenance": "unknown",
    "unknown": ["context_window", "max_output_tokens"],
    "output_cap_probe": {
      "max_tokens": 32,
      "successful_cases": 3,
      "total_cases": 3,
      "proves_chat_completion_at_cap": true,
      "proves_max_output": false,
      "max_output_tokens_not_inferred": true
    }
  },
  "probes": ["...three per-case identity/usage/response_chars/status records..."],
  "manual_import": {"status": "ready_for_review", "reported_identity": "candidate evidence only", "input_calibration": "candidate evidence only"},
  "result": "pending_manual_review",
  "activation": "not_performed"
}
```

**Diagnostic success is not qualification.** `result: "pending_manual_review"` only means the diagnostic probes and calibration completed consistently; it does not make the route qualified by itself, does not change `Settings`, and does not open admission. `manual_import` is a review preview consumed only by the explicit Stage 6.9 `import` command, which rejects corrupt, unsupported, unsuccessful, stale or incompatible reports and preserves all unrelated settings and routes. A report with `result: "incomplete"` or `"invalid"` may still be written so completed case diagnostics are preserved. The CLI exits `0` after writing a report or completing a preview/import, `1` for an operational/configuration/report-write/import-validation failure, `2` for invalid selection/usage (including a missing `--live` flag, conflicting selection options or repeated options), and `130` for cancellation; serialization, validation, non-finite-number and write failures produce concise safe messages rather than raw tracebacks or secret-bearing exception text. Always inspect `result`, `identity.verified`, `usage.status`, `calibration.status`, per-field capability provenance and `fingerprint_valid`. Unknown output/context capability values must be supplied from real documentation or explicit operator evidence before any later manual import; they are never inferred from these probes, and diagnostic success is not route activation.

## Running tests

The full project check consists of two required suites: the isolated Python regression suite and the standalone JavaScript UI suite. Run both from the repository root.

Windows CMD:

```cmd
.\.venv\Scripts\python.exe tests/run_isolated.py -q
node --test tests/test_cohort_ui.js
```

PowerShell accepts the same commands. On Linux/macOS, run `.venv/bin/python tests/run_isolated.py -q` for the Python suite and `node --test tests/test_cohort_ui.js` for the UI suite.

The isolated Python runner avoids loading the local `.env`, including the module-level app. Python tests use FakeAI/controlled provider responses and temporary SQLite databases; they do not establish live provider availability or real model output quality. `python -m pytest -q` is a conventional alternative for the Python suite, but imports can load `.env`; use the isolated runner when that must not happen.

The JavaScript UI test is separate: `pytest` does not collect `tests/test_cohort_ui.js`, and Node.js is required only for this renderer suite. It loads the actual `app/static/app.js` in a Node `vm` context and checks readiness/cohort display, warnings, excluded versus failed states, review coverage, and historical Protocol v1 rendering without network or third-party DOM dependencies.

Tests cover full collective flow, parallel dispatch, blind packages, identity conflicts, ties, budgets, persistence ambiguity, cancellation, shutdown, and migration/history preservation. Lifecycle deadline coverage uses a test-only controlled event-loop clock advanced only after the fake judge enters synthesis, guaranteeing that the configured council timeout occurs during synthesis without changing production budgets. A test count is not a correctness guarantee. During the documentation audit, Python version, installed dependency consistency, and Uvicorn CLI availability were checked; no live AI call or production-database startup was performed.

## API overview

| Method and path | Behavior |
| --- | --- |
| `GET /` | Bundled browser UI |
| `POST /api/council` | Body `{"question":"Explain SQLite WAL limitations"}`; returns `202`, session ID, status URL, and `Location` |
| `GET /api/council/{session_id}` | Current status, answers, identity fields, review batches, individual pairs, collective result, snapshot, warnings, and historical Judge if present |
| `POST /api/council/{session_id}/retry` | Terminal sessions only; new v2 session with the same question and `retry_of_session_id`; old record unchanged |
| `GET /api/history?limit=20&offset=0` | Paginated history; limit `1..100`, nonnegative offset |
| `GET /api/readiness` | Current admission readiness and qualified cohort, including active/excluded slots and any reduced-diversity warning |
| `GET /api/health` | Database probe plus limited admission-readiness information |
| `GET /docs`, `GET /openapi.json` | Interactive reference and generated schema |

New results retain legacy `experts` and nullable `judge` API fields; inspect `collective_result.final_text`, not `judge.text`, for a v2 synthesis. Collective database rows are returned as dictionaries; JSON-in-Text fields such as `aggregated_scores`, `review_coverage`, `tied_slots`, `errors`, and `recommendations` remain JSON strings inside the API response. Generation usage is in `config_snapshot` rather than `SlotOut` token fields.

POST is not idempotent. If its response is lost, inspect history before resubmitting. There is no public cancellation, streaming, resume, or delete endpoint. Capacity returns `429`; readiness/storage acceptance failures return `503`; retry of a nonterminal session returns `409`; unknown records return `404`. HTTP/validation errors use FastAPI's `detail` field, while security middleware and uncaught internal errors use `error` with a request ID. These are not one uniform error envelope.

The browser supports question submission, readiness and admission-cohort display, polling, paginated history, and retry. For Protocol v2 sessions it shows participant answers and identity/error details, review coverage, scores, selection outcome/evidence, and final synthesis, while historical Protocol v1 sessions retain the participant and Judge view.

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
| `app/config.py` | Fixed route chains, settings, identity/capability/rating catalogs, readiness and admission gate |
| `app/cohort.py` | Immutable admission cohort snapshot with active/excluded slots and saved-cohort session resolution |
| `app/fingerprint.py` | Deterministic non-secret configuration fingerprints and implementation-contract digest |
| `app/orchestrator.py` | Sole v2 execution flow, deadlines, persistence ownership, finalization |
| `app/collective_ai.py`, `app/ai.py` | Budgeted concrete attempts, explicit dispatch binding; FreeLM low-level transport, response metadata, error classification and single-route diagnostic `probe` |
| `app/qualification/` | Stage 6.8 fixed-route inventory, versioned synthetic probe suite, identity/usage/calibration report builder, safe JSON output and administrative CLI, plus Stage 6.9 validated manual report import into route configuration |
| `app/budget.py` | Input estimates, atomic reservations, settlement, cancellation-safe accounting |
| `app/peer_review.py`, `app/reviews.py` | Blind packaging/parsing and pure evidence/selection rules |
| `app/collective_store.py`, `app/collective_reconcile.py` | Transactional writes and reevaluation of saved evidence |
| `app/db.py`, `app/collective_db.py` | Legacy/collective ORM models and cancellation-safe SQLite resource handling |
| `app/migrations.py` | Schema versioning, consistent pre-migration backup, transactional upgrade |
| `app/static/` | Bundled HTML/CSS/JavaScript browser UI (Protocol v2 and historical Protocol v1 rendering); no build step |
| `tests/`, `tests/run_isolated.py` | Python regression tests (including qualification CLI fakes and `MockTransport`), standalone JavaScript UI test, fakes, and environment-isolated test entry point |

## Limitations

- Local single-process use only. Multiple workers can conflict with recovery and process-local task ownership.
- Defaults are not an operational model catalog. Readiness requires route-keyed evidence and does not guarantee a completed council; catalogs are empty by default.
- Blindness removes server-supplied metadata, not identifying text a model may put in its own answer. Model judgments are untrusted external output; prompt instructions do not provide a security boundary or verified truth.
- Default models can overlap after fallback. Opaque routes can be unusable under strict capacity/identity requirements. Identity, route-capability, and calibration catalog evidence require operator maintenance; `CAPABILITY_RATINGS` is optional compatibility data and does not affect current scoring or tie resolution.
- The 512-token generation default may be insufficient for substantial code. Long questions/review/synthesis inputs can be rejected by context or stage budgets rather than truncated; synthesis reserve does not guarantee that its full input fits.
- Cancellation/timeouts are cooperative. Shutdown prioritizes draining SQLite work over a hard exit deadline. SQLite cancellation handling uses internal SQLAlchemy/aiosqlite integration details tied to pinned dependencies.
- Snapshots are not complete reproducibility manifests: they do not capture the full effective provider configuration, prompts, catalogs, ratings, or every stage's usage. Startup reconciliation restores the saved cohort snapshot for v2 sessions that carry one; historical sessions without a cohort use the legacy fallback based on current settings.
- Questions and responses are stored in plaintext SQLite; no encryption, retention policy, automatic deletion, or periodic backup is implemented. Backup files also contain user data.
- No live-provider, pricing, free-quota, cross-platform installation, or real-answer-quality guarantee is implied. The browser UI presents Protocol v2 results but does not expose every raw snapshot or metadata field.

## License

FreeAICouncil is released under the [MIT License](LICENSE). The full text and copyright notice are in the [LICENSE](LICENSE) file.
