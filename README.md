# Knowledge Assistant — Capstone

A 30-week build of a Q&A assistant over a small document corpus (Agentic AI & RAG Engineering).
This repo has **two tracks**. Knowing which track a file belongs to is the whole discipline.

---

## The two tracks

```
<name>-capstone/
│
├── practice_examples/        ← LEARNING TRACK  (throwaway demos, by week)
│   ├── week01/               how does one LLM call work?
│   ├── week02/               Pydantic / async / retry / SQLite
│   ├── week03/               pytest, mocking, FastAPI, streaming
│   └── week04/               tokens & cost, structured outputs, real streaming,
│                             the OpenAI API studied field by field
│
├── src/pipeline/             ← APPLICATION TRACK  (the real system, kept & grown)
│   ├── settings.py             typed config — every feature switch lives here
│   ├── models.py               Question · Answer · LLMCallRecord (one definition each)
│   ├── errors.py               exception hierarchy; retryable vs terminal
│   ├── cost.py                 token pricing; billed cost and worst-case estimate
│   ├── schemas.py              the structured-output tool schema
│   ├── token_guard.py          pre-call estimation and the budget ceilings
│   ├── llm_client.py           real OpenAI calls: streaming + structured + observability
│   ├── fake_llm.py             offline stand-in with the identical contract
│   ├── recorder.py             persists every call, wherever it was made from
│   ├── pipeline.py             async batching, retry, run summary
│   ├── store.py                SQLite: runs · answers · llm_calls, with migration
│   ├── query_results.py        CLI over the saved data
│   └── logging_config.py       JSON logger
│
├── api/main.py               ← HTTP surface (FastAPI)
├── ui/app.py                 ← Streamlit UI — the app you run
├── tests/                    ← 61 tests, all offline
├── data/                     ← inputs (questions.csv now → your corpus later)
└── docs/adr/                 ← design decisions, the "why" (0001, 0002, 0003)
```

**`practice_examples/`** = how a concept *works*. Messy is fine. You would never ship it.
**`src/`** = the real application. Written to a keep-it standard. This is the product.

### The one rule (where does a file go?)

> **"Would this file be part of the final product?"**
> **No →** `practice_examples/weekNN/` · **Yes →** `src/`

---

## Setup (once)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "OPENAI_API_KEY=sk-your-key" > .env     # never commit this file
```

## Run the app

```bash
streamlit run ui/app.py --server.port 8501
```

Then open <http://localhost:8501>. One process — the UI imports the pipeline directly,
so there is no second server to start.

**No API key, or no credits?** Flip **Offline fake LLM** in the sidebar. Every switch,
tab, table and log behaves identically; the answers come from a canned table instead of
the API.

### Other entry points

```bash
python -m src.pipeline.pipeline                 # batch run over data/questions.csv
python -m src.pipeline.query_results --usage    # lifetime token and cost totals
uvicorn api.main:app --reload --port 8000       # HTTP API + docs at /docs
pytest                                          # the whole suite, offline
```

---

## The four Week 5 switches

All four are fields on `Settings` (`src/pipeline/settings.py`) and nothing else. That is
what lets the Streamlit sidebar change them live, the API override them per request, and
the tests cover every combination. See [ADR 0003](docs/adr/0003-observability-guard-structured-output.md)
for the reasoning behind each.

| Switch | Default | What it does |
|---|---|---|
| `enable_streaming` | `False` | Calls the API with `stream=True`. Usage is still captured via `stream_options`, so streaming costs you nothing in observability. |
| `enable_token_guard` | `True` | Estimates prompt tokens and worst-case cost with tiktoken **before** the request is sent, and rejects the call if `max_prompt_tokens` or `max_estimated_cost_usd` is exceeded. |
| `use_structured_output` | `True` | Forces the model to fill a declared schema: content · confidence · sources · sentiment · translation, in `translation_language`. |
| `use_fake` | `False` | Routes every call to the offline fake LLM — no key, no network, no cost. |

Override any of them from the environment with a `KA_` prefix, without editing code:

```bash
KA_USE_FAKE=true KA_ENABLE_STREAMING=true KA_TRANSLATION_LANGUAGE=Hindi streamlit run ui/app.py
```

`OPENAI_API_KEY` is deliberately **not** a `Settings` field. Secrets stay in the
environment, where they cannot be serialised into a log line, a results file or a
database row by accident.

---

## Observability: every call, in two places

Every OpenAI call — streamed or not, structured or not, succeeded, failed, or refused
by the guard — produces one record carrying **content, finish reason and the full usage
block**, plus cost, latency, the dated model snapshot that served it, and the provider's
request id.

It goes to **both**:

- `logs/pipeline.log` — one JSON object per line, greppable, no regex parsing needed.
- `results.db`, table `llm_calls` — one row per call.

`llm_calls` is separate from `answers` because they count different things: a question
answered on the third attempt is one answer and three calls, and a question the guard
rejected is one call and no answer.

```bash
python -m src.pipeline.query_results --calls              # recent calls
python -m src.pipeline.query_results --calls --rejected   # what the guard refused
python -m src.pipeline.query_results --usage              # lifetime totals
```

---

## Database schema (v2)

| Table | One row per | Notes |
|---|---|---|
| `runs` | pipeline execution | opened before the first call, completed at the end |
| `answers` | answered question | structured fields + flattened usage |
| `llm_calls` | **API call** | content, finish_reason, usage; `status` = `ok`/`rejected`/`error` |

Databases written by the Week 4 code **upgrade in place** — `connect()` reads
`PRAGMA table_info` and adds any missing columns. Old rows stay readable; no
dump-and-reload.

---

## The weekly workflow (every week, same ritual)

1. **Pull** — `git pull`
2. **Make this week's practice folder** — `mkdir -p practice_examples/weekNN`
3. **Learn (hands-on first)** — small demos in `practice_examples/weekNN/`.
   *Question: how does this work?*
4. **Apply** — take what you learned into `src/`.
   *Question: now build the real thing with it.*
5. **Document** — add an ADR in `docs/adr/` when you make a real design choice.
6. **Commit & push** — both tracks travel together.
