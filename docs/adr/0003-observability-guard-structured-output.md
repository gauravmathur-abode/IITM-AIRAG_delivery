# ADR 0003 — Call Observability, a Pre-call Budget Guard, and Structured Output

- **Status:** Accepted
- **Date:** Week 5
- **Deciders:** <your name>
- **Supersedes:** nothing. Extends ADR 0002 additively.

## Context

Week 4 taught the API itself: `response.usage`, `finish_reason`, tiktoken, streaming,
and tool-calling. Week 5 is where those move from demos in `practice_examples/` into
the product. Four gaps in the Week 4 `src/` code drove this:

1. **Calls were invisible.** `ask_llm` logged `asked: <question>` and threw the
   response object away. The usage block — the billing truth — was read only to
   compute a cost, and `finish_reason` was checked for `length` and then discarded.
   With no record of what each call cost or how it ended, neither a cost
   investigation nor a truncation investigation had anything to read.

2. **Nothing stopped an expensive call.** `estimate_prompt_tokens` was called and
   its result logged, then the request went out regardless. The estimate was
   decoration. One pasted document, or one retrieval context that grew in Week 8,
   and the bill arrives before anyone notices.

3. **Structured output was half-built.** The schema had `content`, `confidence`
   and `sources`, and only the non-streaming path used it. The streaming path
   ignored it entirely and returned plain text.

4. **The models had drifted.** `Question`/`Answer` were declared twice — once in
   `fake_llm.py` and again inside `pipeline.py` — and only the fake copy had grown
   the new fields. `store.py` importing `Answer` from `pipeline.py` also created an
   import cycle, worked around with a deferred import.

## Decisions

### 1. One record per call, logged and persisted

Every call produces an `LLMCallRecord` carrying content, `finish_reason`, the full
usage block (including `cached_tokens` and `reasoning_tokens` where the model
provides them), cost, latency, the dated model snapshot and the provider's request
id. It is written to `logs/pipeline.log` as one JSON line and to a new `llm_calls`
table.

`llm_calls` is **separate from `answers`** because they count different things. A
question answered on the third attempt is one answer and three calls; a question
the guard rejected is one call and no answer. Folding them together makes "how many
calls did we make" unanswerable — which is where a cost or rate-limit investigation
starts.

Records are written on **failure paths too**, with `status` set to `error` or
`rejected`. A call that burned tokens and then returned an unusable payload still
cost money; a cost total that omitted it would understate the bill.

Persistence is a property of *making a call*, not a step each caller performs — the
client announces to `recorder.py`, which writes the row. Three call sites (batch,
API, UI) would otherwise eventually diverge, with one of them forgetting.

### 2. A pre-call guard with two ceilings, off by a switch

`enable_token_guard` turns on `check_budget`, which runs before the request is
built into a network call and enforces:

- `max_prompt_tokens` — a size ceiling, and
- `max_estimated_cost_usd` — a money ceiling, priced against the **worst case**
  (estimated prompt + the *full* `max_completion_tokens` budget).

Two ceilings rather than one because they catch different failures: a huge prompt
on a cheap model, and a modest prompt on an expensive one.

The estimate counts the tool schema, which is billed as input and can exceed a short
question — an estimate that ignored it would systematically undershoot in exactly
the configuration we ship by default.

Rejections raise `BudgetExceededError`, which the retry wrapper re-raises
immediately. The verdict is a deterministic function of the prompt and the settings,
so a second attempt computes the identical estimate and fails identically.

Over HTTP a rejection maps to **402 Payment Required**, not 500: the request was
understood and the server is healthy — we declined to spend the money.

### 3. Structured output via tool-calling, extended and switchable

`use_structured_output` forces the model to fill a declared schema:
`content` · `confidence` · `sources` · `sentiment` · `translation`.

Tool-calling over prompt-and-parse for the reason Week 4's Stage 2 demonstrates:
free-text JSON breaks *intermittently*, only when the model gets chatty, so it
passes every test and fails in production.

`sentiment` is constrained with `enum` so downstream code can branch without
normalising free text. `translation_language` is a setting, and the schema is
therefore **built per call** rather than declared as a constant — the model only
honours the language named in the schema it is shown.

`sources` is **not required by default**. Until the retrieval corpus arrives in
Week 8 there is nothing real to cite, and a model told citations are mandatory will
invent plausible ones. `require_sources` turns it on when there is something to cite.

`confidence` is recorded as the model's **self-report**, not a calibrated
probability. It is useful for ranking and for flagging answers to review; it is not
evidence the answer is right.

### 4. Streaming as a transport switch, not a different feature

`enable_streaming` selects `stream=True` with
`stream_options={"include_usage": True}`. Without that option a streamed call
reports zero tokens and zero cost — streaming would silently cost us the billing
data decision 1 exists to capture.

All four combinations of streaming × structured are supported and converge on the
same `LLMCallRecord`, so no caller branches on them.

Under streaming *and* structured output the deltas are fragments of the tool call's
JSON arguments, not readable text. Emitting them raw would show the user
`{"content": "Retrie`; buffering until the end would discard the point of
streaming. `extract_partial_content` decodes the partial JSON string up to the last
complete character, stopping cleanly where an escape sequence is split across
chunks.

### 5. Models consolidated into `models.py`

`Question`, `Answer` and `LLMCallRecord` now live in one module that depends on
nothing else in the package. The duplicate definitions are gone and the import
cycle with it, so the deferred import in `store.py` is no longer needed.

## Schema change

`SCHEMA_VERSION = 2`.

- **New table `llm_calls`** — one row per API call, any status.
- **`answers` gains** `model_version`, `request_id`, `sentiment`, `translation`,
  `translation_language`, `finish_reason`, `prompt_tokens`, `completion_tokens`,
  `total_tokens`, `latency_ms`, `streamed`, `structured`.
- **`runs` gains** `n_failed`, `n_rejected`, token totals, `model`, `streamed`,
  `structured`.

Migrated **in place**. `CREATE TABLE IF NOT EXISTS` will not add a column to a table
that already exists, so `connect()` reads `PRAGMA table_info` and issues
`ALTER TABLE … ADD COLUMN` for anything missing. Every new column is nullable or
defaulted, so Week 4 rows stay readable and no dump-and-reload is needed. The
migration is idempotent and runs on every connect.

`runs` rows are now opened by `begin_run` *before* the first call, because every
`llm_calls` row references its run. A side benefit: a run that crashes mid-flight
leaves a row behind with `n_questions = 0`, which is visible evidence. A row written
only on success would leave nothing.

## Consequences

**Gained.** Every call is auditable after the fact, in two places. Cost is bounded
before it is incurred, by policy rather than by vigilance. Answers carry confidence,
sentiment and a translation without a second call. Streaming is a UX choice with no
observability penalty. Four features are four fields on one `Settings` object, which
is what lets the Streamlit sidebar drive them live and lets the tests cover every
combination.

**Paid.** More moving parts: `models`, `errors`, `schemas`, `token_guard`,
`llm_client` and `recorder` where there was one `pipeline.py`. A schema that must be
migrated rather than recreated. Structured output costs input tokens for the schema
on every call and constrains the model's phrasing. The partial-JSON decoder is
genuinely fiddly code — it is covered by eleven boundary cases in
`tests/test_llm_client.py` precisely because reviewing it is harder than testing it.

**Deliberately not done.** No retry budget across a whole run (per-question retries
only). No caching of identical prompts. No calibration of the model's self-reported
confidence against actual correctness — that needs an evaluation set, which is a
later week.
