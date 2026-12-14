# Smart Meeting Summary Generator

Turns raw meeting notes or transcripts into a structured summary: **agenda/topics, key decisions, action items (owner + due date)**.
Built around one idea: *an extraction tool that is allowed to say "nothing here"* rather than a summariser that fills gaps.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add DEEPSEEK_API_KEY (or ANTHROPIC_API_KEY); leave empty to run offline in mock mode

streamlit run streamlit_app.py                     # UI
python -m meeting_summarizer.cli summarize samples/weekly_sync_2026-12-07.txt
uvicorn meeting_summarizer.api:app --reload        # REST API (docs at /docs)
pytest -q                                          # 12 tests, no network needed
```

**Demo of the RAG bonus:** summarise `samples/weekly_sync_2026-12-07.txt`, then `samples/weekly_sync_2026-12-14.txt`
(same series, a week later). The second run is given the first meeting's decisions/actions as background context.

## Architecture

```
 TranscriptSource ──► RawTranscript ──► MeetingSummarizer (service.py)
 (Text | File |                          │
  Audio→Transcriber)                     ├─► PastMeetingRetriever ──► <past_context>   (RAG, bonus)
                                         │        ▲
                                         │     MeetingStore (JSON; swap for SQLite/pgvector)
                                         │
                                         ├─► per-section LLM call (parallel) ──► Pydantic schema
                                         │      DeepSeek (or Claude), forced tool-use, temperature 0
                                         │
                                         └─► grounding.verify_items()  ──► drop/flag unsupported items
                                                  │
                          Streamlit UI / FastAPI / CLI  ◄── Meeting (agenda, decisions, action_items, warnings)
```

| Module | Responsibility |
|---|---|
| `ingestion/` | `TranscriptSource` interface. `AudioSource` + `Transcriber` are the **audio integration point**: implement `transcribe()` (e.g. faster-whisper + diarization) and nothing else changes. |
| `llm/` | `LLMClient` interface → `DeepSeekClient` (primary) and `AnthropicClient` (alternative), plus `MockLLM` (offline heuristics for dev/tests/demo). |
| `sections.py` | Section registry (schema, prompt instruction, editable columns). New section = one entry. |
| `prompts.py` | System + per-section prompts; transcript delimited and treated as data. |
| `grounding.py`, `dates.py` | Deterministic verification code, no LLM involved. |
| `memory/` | `MeetingStore` + `PastMeetingRetriever` with a pluggable `Embedder` (TF-IDF default). |
| `service.py` | Orchestration: `summarize`, `regenerate_section`, `update_section`. |

## AI choice and reasoning

**DeepSeek (`deepseek-chat`, configurable via `DEEPSEEK_MODEL`) using forced tool use.** DeepSeek's OpenAI-compatible API is called with
function calling and `tool_choice` pinned to the section's tool, so the model can only respond by filling a JSON schema derived from the
Pydantic models — no free-text drift, output is machine-checkable. Temperature is 0. One retry on schema-invalid output.
The LLM sits behind a 1-method interface (`generate_structured`), so another provider is a ~30-line adapter (an Anthropic/Claude adapter is included as an alternative).

**One LLM call per section** (instead of one big call): sections are independent, run in parallel, and it makes "regenerate only
action items" natural. The cost is some repeated input tokens; acceptable for meeting-sized inputs, and prompt caching would offset it.

## Hallucination management (the core of the design)

| Risk | Mitigation |
|---|---|
| Invented decisions/actions | Every item must carry an **`evidence` quote**. Code checks the quote against the transcript (normalised, contiguous-match ratio ≥ 0.85). Failures are **dropped** (default) or **flagged** `grounded=false` (`DROP_UNGROUNDED=false`) and always listed under "Verification notes". |
| Proposals mistaken for decisions | Prompt defines a decision as *explicit group agreement*; ideas/opinions/questions excluded; empty list is explicitly valid. In the sample, "Let's not decide today" yields **no** decision. |
| Invented owners | Owner must be a named person who appears in the transcript; vague owners ("team", "TBD") and unseen names are cleared to `null`. |
| Invented/miscalculated dates | LLM copies the deadline **as spoken**; `dates.resolve_due()` converts to ISO deterministically using the meeting date. Ambiguous phrases ("next sprint") stay `null`. |
| RAG contaminating facts | Past context is labelled background; prompt forbids extracting from it or citing it. Evidence is verified against the **current** transcript only, so a fact can't be imported from a past meeting. |
| Prompt injection in transcripts | Transcript is delimited, `</transcript>` is stripped, and the system prompt says transcript text is data, not instructions. |
| Model fills silence | Temperature 0, "omit when unsure" rule, no minimum item count. |

**Known limits:** the check proves an item is *quoted from* the transcript, not that it is *interpreted correctly*
(e.g. a real quote used for the wrong conclusion). Mitigation is the visible evidence column so a human can audit quickly.

## Bonus features

- **RAG over past meetings:** the store indexes *verified summaries* (title, topics, decisions, actions), which are smaller and cleaner than raw transcripts. Retrieval = TF-IDF cosine + a bonus for same-title (recurring series). Top-3 above a min score are injected as `<past_context>`. Toggle per run.
- **Editable summary + single-section regeneration:** the UI tables are editable; **Save** records edits (changed/new rows get `origin="user"`). **Regenerate** re-runs one section with optional guidance ("only items with deadlines"), passes the other sections as read-only context, leaves them untouched, and **keeps user-authored rows**.

## Technical decisions / trade-offs

- **Pydantic raw vs final models:** the LLM never sees or sets provenance fields (`grounded`, `origin`, ISO date); only code does.
- **JSON-file store:** zero setup for a prototype; behind a 3-method interface (`save/get/list`).
- **TF-IDF embeddings:** no extra service/key, deterministic and testable; the `Embedder` interface is where a dense model + vector DB would go.
- **Mock LLM:** rule-based, for offline dev and CI. It is *not* a quality baseline.

## Testing

`pytest -q` covers: header/speaker parsing, end-to-end extraction, **fabricated items dropped**, invented owners cleared, flag-vs-drop mode,
single-section regeneration isolation, user-edit survival, RAG injection on/off, prompt-injection delimiter, evidence scoring and date resolution.
The real DeepSeek/Anthropic adapters need keys and aren't exercised in CI (the DeepSeek client is covered by a mocked test); run
`python -m meeting_summarizer.cli summarize <file> --provider deepseek` to verify end-to-end.

## What I'd do next

1. Audio: `Transcriber` implementation with diarization (speaker names drive owner accuracy).
2. Evaluation set: labelled transcripts, precision/recall for decisions & actions, groundedness rate tracked per prompt/model change.
3. Dense embeddings + pgvector; per-project/series scoping; action-item status carry-over ("still open from last week").
4. Chunking + map-reduce for very long meetings; prompt caching to cut per-section input cost.
5. Auth + per-user stores; PII redaction before sending transcripts to a third-party model.
