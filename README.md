# Smart Meeting Summary Generator

Turns raw meeting notes or transcripts into a structured summary: **agenda/topics, key decisions, and action items (owner + due date)**.
Built around one idea: *an extraction tool that is allowed to say "nothing here"* rather than a summariser that fills gaps.
Historical meetings are retrieved semantically and injected as context for continuity — but can never create new decisions.

## Quick start — run locally without an API key (offline / mock mode)

Everything runs offline with the built-in rule-based `MockLLM` — no key, no network, no cost.

```powershell
cd meeting--summary--generator
pip install -r requirements.txt

# 1. Tests (no API key needed)
python -m pytest -q

# 2. CLI — force the offline mock extractor
python -m meeting_summarizer.cli summarize samples\weekly_sync_2026-12-07.txt --provider mock

# 3. Web UI — choose LLM provider = "mock" in the sidebar
python -m streamlit run streamlit_app.py

# 4. REST API — docs at http://127.0.0.1:8000/docs
python -m uvicorn meeting_summarizer.api:app --reload
```

To guarantee no key is picked up from `.env`, clear the environment variables first (optional):

```powershell
$env:DEEPSEEK_API_KEY = ''
$env:ANTHROPIC_API_KEY = ''
$env:EMBEDDING_BACKEND = 'hash'   # skip loading the embedding model (deterministic offline fallback)
```

With both keys empty, `auto` provider falls back to `mock`. When you have a key, add it to `.env` and the same commands use DeepSeek (or Anthropic) automatically.

## 1. Project overview

- **Input:** raw pasted text, a sample transcript, or an uploaded `.txt` file (plus an audio integration point).
- **Extraction:** one LLM call per section (agenda / decisions / action items), run in parallel, with forced tool-use so the model can only answer by filling a Pydantic-derived JSON schema.
- **Grounding:** every decision and action item must quote the transcript; deterministic code verifies the quote, clears invented owners, and resolves due dates.
- **Memory:** meetings are stored in **SQLite** (relational) and their transcript chunks are embedded and indexed in **ChromaDB** (vectors) for semantic retrieval.
- **Interfaces:** Streamlit UI, FastAPI REST API, and a CLI.

## 2. System architecture

```
 TranscriptSource ──► RawTranscript ──► MeetingSummarizer (service.py)
 (Text | File |                          │
  Audio→Transcriber)                     ├─► chunk_transcript() ──► Embedder ──► ChromaVectorStore
                                         │   (char/token aware)    (memory/embeddings)   (memory/vector_store)
                                         │        │
                                         │        └─► map-reduce for long transcripts (service.py)
                                         │
                                         ├─► PastMeetingRetriever (HYBRID) ──► <past_context>
                                         │     dense (Chroma) + BM25 → RRF → optional cross-encoder rerank
                                         │
                                         ├─► per-section LLM call (parallel) ──► Pydantic schema
                                         │      DeepSeek (or Claude), forced tool-use, temperature 0
                                         │
                                         ├─► grounding.verify_items() ──► drop/flag unsupported items
                                         ├─► lifecycle.carry_forward_incomplete() ──► carried_tasks
                                         ├─► version history (SummaryVersion) on summarize/edit/regenerate
                                         │
                                         └─► MeetingStore (SQLite) ◄── Meeting
                                                  │
                          Streamlit UI / FastAPI / CLI  ◄── (agenda, decisions, action_items, carried_tasks, warnings)
```

| Module | Responsibility |
|---|---|
| `ingestion/sources.py` | `TranscriptSource` interface. `AudioSource` + `Transcriber` are the **audio integration point**. |
| `ingestion/chunker.py` | Configurable, speaker-aware, character- or token-aware chunking. |
| `llm/` | `LLMClient` interface → `DeepSeekClient` (primary), `AnthropicClient` (alternative), `MockLLM` (offline heuristics). |
| `memory/embeddings.py` | `Embedder` interface → `SentenceTransformerEmbedder` (all-MiniLM-L6-v2) + offline `HashEmbedder` fallback. |
| `memory/bm25.py` | Dependency-free BM25 keyword retrieval (keyword leg of hybrid search). |
| `memory/reranker.py` | `Reranker` interface → `CrossEncoderReranker` (optional) + `NullReranker`. |
| `memory/vector_store.py` | `VectorStore` interface → `ChromaVectorStore` (cosine, persistent). |
| `memory/store.py` | `MeetingStore` → SQLite via SQLAlchemy; also records/deletes summary versions. |
| `memory/retriever.py` | `PastMeetingRetriever` — hybrid retrieval (dense + BM25 + RRF + rerank). |
| `database/` | SQLAlchemy models (`meetings`, `topics`, `decisions`, `action_items`, `summary_versions`) and session factory. |
| `lifecycle.py` | Action-item status, carry-forward and de-duplication (all deterministic code). |
| `evaluation/` | Labelled dataset + precision/recall metrics + JSON/Markdown report. |
| `privacy.py` | Optional PII masking before external LLM calls. |
| `sections.py`, `prompts.py` | Section registry and prompts (`PROMPT_VERSION` recorded in history). |
| `grounding.py`, `dates.py` | Deterministic verification and date resolution, no LLM involved. |
| `service.py` | Orchestration: `summarize` (incl. map-reduce), `regenerate_section`, `update_section`, `update_action_item_status`, `delete_meeting`, `get_versions`. |

## 3. Technology choices and reasoning

- **DeepSeek (`deepseek-chat`) with forced tool use.** The OpenAI-compatible API is called with function calling and `tool_choice` pinned to the section's tool, so the model can only respond by filling a JSON schema derived from the Pydantic models — no free-text drift. Temperature 0, one retry on invalid output. The LLM sits behind a 1-method interface (`generate_structured`); an Anthropic adapter is included as an alternative.
- **Pydantic raw vs final models.** The LLM never sees or sets provenance fields (`grounded`, `origin`, `due_date_iso`); only code does.
- **SQLite (via SQLAlchemy) for facts.** Meetings, topics, decisions and action items are relational data with owners, due dates and timestamps — SQL is the natural fit.
- **ChromaDB for vectors.** Transcript chunks + embeddings are high-dimensional data that needs similarity search; ChromaDB gives persistent, metadata-filterable vector storage without standing up a separate service.
- **Sentence Transformers (`all-MiniLM-L6-v2`) for embeddings.** A small, fast, well-known model whose 384-dim vectors are a good quality/latency trade-off for meeting-sized text.
- **Why SQLite and ChromaDB are separate:** the relational store is the source of truth for *what was decided/assigned* (exact, auditable, editable rows), while the vector store answers *which past chunks are relevant* (approximate, semantic). Keeping them apart means facts can be edited without re-embedding, and the vector store can be rebuilt independently.

## 4. SQLite schema overview

- **`meetings`** — id (PK), title, date, transcript, summary_markdown, participants (newline-joined), use_history, model, warnings (JSON), created_at, updated_at.
- **`topics`** — id (PK), meeting_id (FK), title, summary, evidence, grounded, origin.
- **`decisions`** — id (PK), meeting_id (FK), decision, rationale, evidence, grounded, origin.
- **`action_items`** — id (PK), meeting_id (FK), task, owner, due_date, due_date_iso, evidence, grounded, origin, **status** (`pending`/`in_progress`/`completed`/`overdue`), **original_meeting_id**, **is_carried**, **last_updated**.
- **`summary_versions`** — id (PK), meeting_id (FK), version, kind (`original`/`edited`/`regenerated`), section, model, prompt_version, changes (JSON), snapshot (JSON), created_at.

Relationships use `meetings.id → topics/decisions/action_items/summary_versions.meeting_id` with delete-orphan cascades, so saving a meeting replaces its children atomically and deleting it removes everything.

## 5. ChromaDB and embedding workflow

1. The transcript is split into overlapping, speaker-aware chunks (`chunker.py`).
2. Chunks are embedded in batches by `SentenceTransformerEmbedder` (L2-normalised).
3. Each vector is added to the `meeting_chunks` Chroma collection (cosine space) with metadata: `meeting_id`, `title`, `date` (ISO), `date_iso` (sortable int), `chunk_index`, and `source` (e.g. `abc123:chunk:2`).
4. Every vector is therefore traceable back to its meeting and its exact chunk.

The model is loaded lazily and cached at module level, so it is never re-loaded per request. `EMBEDDING_BACKEND=hash` (or `auto` when the model is unavailable) provides a deterministic offline fallback for tests and demos.

## 6. Hybrid search (dense + keyword)

Retrieval fuses two independent legs:

1. **Dense semantic search** — the query is embedded with `all-MiniLM-L6-v2` and matched against chunks in ChromaDB using cosine similarity. This finds paraphrases and related meaning.
2. **BM25 keyword search** — a dependency-free BM25 index over the same chunks finds exact-term matches, which dense models sometimes miss (rare names, product codes).

The two ranked lists are combined with **Reciprocal Rank Fusion (RRF)**: each chunk scores `1/(k + rank)` in every list it appears in, and the scores are summed (`RRF_K`, default 60). Optionally, the fused candidates are reranked by a **cross-encoder** (`RERANKER_MODEL`) for higher final accuracy.

Results carry the source meeting id, chunk ids, dense similarity, BM25 score and the fused/reranked relevance, are filtered by `RAG_MIN_SCORE` and metadata (exclude the current meeting, optional date range), and handle empty results gracefully. The current meeting's chunks are always excluded, so history can never contaminate current extraction.

## 7. RAG workflow

When `use_history` is enabled, `PastMeetingRetriever` injects the most relevant past chunks as `<past_context>` into the section prompt. The context also includes that meeting's previously recorded decisions/action items (with status) for continuity. The current meeting's own chunks are always excluded, and the prompt forbids treating historical context as the source of a new item.

## 8. Action item continuity

Action items carry a `status` (`pending` → `in_progress` → `completed`; `overdue` is *derived* when the due date has passed). After summarising, `lifecycle.carry_forward_incomplete` copies incomplete tasks from past meetings into `meeting.carried_tasks` with their `original_meeting_id`, deduplicated against the current meeting's tasks (normalised task + owner). Statuses change only via an explicit user/API action — an ambiguous discussion never auto-completes a task.

## 9. Long transcript processing

Transcripts above `MAP_REDUCE_THRESHOLD_CHARS` are processed with map-reduce: token- or character-aware overlapping chunks are each extracted independently, then items are de-duplicated by their normalised primary field and re-verified against the **full** transcript, so every evidence quote still traces back to the original text.

## 10. Summary version history

Every material change records a `summary_versions` row: the original AI summary, user edits, regenerated sections, and action-item status updates — each with model, prompt version, the changed section, a description of the changes, and a JSON snapshot. Regenerating one section never overwrites user edits in other sections (they are untouched, and user-authored rows are kept).

## 11. Evaluation methodology

`evaluation/` ships a small labelled dataset and computes, per sample and aggregated: decision precision/recall, action-item precision/recall, owner accuracy, due-date accuracy, evidence-grounding rate, and unsupported-decision rate. Evaluation runs with `DROP_UNGROUNDED=false` so unsupported items are flagged and counted. A deterministic sample proves that proposals and "let's not decide today" produce **no** decisions. Reports are emitted as JSON or Markdown (see the `/evaluation` and `/evaluation/report` API endpoints).

## 12. Security and privacy

- API keys come only from environment variables; `.env` is gitignored and `.env.example` has placeholders only.
- `PII_MASK=true` masks emails, phone numbers and card numbers in the text before it is sent to an external LLM (names are preserved because speaker labels drive owner extraction).
- Transcripts are size-validated (empty rejected, oversize truncated with a warning; long inputs use map-reduce instead).
- Exceptions are caught and logged with `logging` (no print); logs never contain transcripts, keys or PII — only meeting ids and event names.
- `delete_meeting` removes a meeting from **both** SQLite and ChromaDB.

## 13. Hallucination prevention strategy

| Risk | Mitigation |
|---|---|
| Invented decisions/actions | Every item must carry an **`evidence` quote**; code checks it against the current transcript (normalised, contiguous-match ratio ≥ 0.85). Failures are **dropped** (default) or **flagged** `grounded=false` (`DROP_UNGROUNDED=false`). |
| Historical context leaking in | `<past_context>` is labelled background and the prompt forbids extracting from it; evidence is verified against the **current** transcript only. A dedicated test proves a past decision cannot become a current one. |
| Proposals mistaken for decisions | Prompt defines a decision as *explicit group agreement*; "Let's not decide today" yields no decision. |
| Invented owners | Owner must be a named person present in the transcript; vague/unseen owners are cleared to `null`. |
| Invented/miscalculated dates | The LLM copies the deadline as spoken; `dates.resolve_due()` converts to ISO deterministically. Ambiguous phrases stay `null`. |
| Prompt injection | Transcript is delimited, `</transcript>` stripped, and labelled as data, not instructions. |
| Model fills silence | Temperature 0, "omit when unsure", no minimum item count. |

**Known limit:** the verifier proves an item is *quoted from* the transcript, not that it is *interpreted correctly*. The visible evidence column lets a human audit quickly.

## 14. Installation

```bash
python -m venv .venv
# Windows:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env   # then add DEEPSEEK_API_KEY or ANTHROPIC_API_KEY
```

`chromadb` and `sentence-transformers` are installed from `requirements.txt`. The first embedding run downloads `all-MiniLM-L6-v2` (~90 MB) and caches it locally.

## 15. Environment variables (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `DEEPSEEK_API_KEY` | — | Primary provider key (auto-selected if set) |
| `DEEPSEEK_MODEL` | `deepseek-chat` | DeepSeek model name |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | API base URL |
| `ANTHROPIC_API_KEY` / `MODEL_NAME` | — / `claude-sonnet-5-5` | Alternative provider |
| `DATABASE_URL` | `sqlite:///data/meetings.db` | SQLAlchemy relational database URL |
| `CHROMA_DIR` | `data/chroma` | ChromaDB persistence directory |
| `EMBEDDING_BACKEND` | `auto` | `sentence-transformers` \| `hash` \| `auto` |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Embedding model name |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `100` | Chunking parameters |
| `CHUNK_UNIT` | `char` | Chunk size unit: `char` or `token` |
| `MAP_REDUCE_THRESHOLD_CHARS` | `12000` | Use map-reduce above this transcript length |
| `RAG_TOP_K` / `RAG_MIN_SCORE` | `3` / `0.05` | Retrieval count / dense similarity threshold |
| `BM25_ENABLED` | `true` | Enable the keyword leg of hybrid search |
| `RRF_K` | `60` | Reciprocal Rank Fusion constant |
| `RERANKER_MODEL` | — | Optional cross-encoder model (empty = disabled) |
| `PII_MASK` | `false` | Mask emails/phones/cards before external LLM calls |
| `GROUNDING_THRESHOLD` | `0.85` | Evidence match threshold |
| `DROP_UNGROUNDED` | `true` | Drop (true) or flag (false) ungrounded items |
| `MAX_TRANSCRIPT_CHARS` | `60000` | Transcript truncation limit |

`.env` is gitignored; see [.env.example](.env.example) for the full template.

## 16. Running the application

```bash
# Web UI
streamlit run streamlit_app.py
# (if the launcher is not on PATH: python -m streamlit run streamlit_app.py)

# REST API (docs at http://127.0.0.1:8000/docs)
uvicorn meeting_summarizer.api:app --reload

# CLI
python -m meeting_summarizer.cli summarize samples/weekly_sync_2026-12-07.txt --provider deepseek
python -m meeting_summarizer.cli summarize samples/weekly_sync_2026-12-07.txt --provider mock --json
```

Leave both API keys empty (or pass `--provider mock`) to run offline with the rule-based mock extractor.

## 17. Tests

```bash
pytest -q
```

The suite (64 tests) needs no API key and no network: it uses `MockLLM` and the deterministic `HashEmbedder`.
It covers embeddings, chunking (char/token), SQLite persistence and deletion, ChromaDB insert/retrieval and metadata
filtering, hybrid retrieval (dense + BM25 + RRF), empty results, historical-context isolation, hallucination prevention,
action-item lifecycle and carry-forward, map-reduce extraction with de-duplication, summary version history, PII masking,
evaluation metrics (including proposals-vs-decisions), FastAPI endpoints, section regeneration isolation,
and all original pipeline behaviour. The DeepSeek client is exercised through a mocked OpenAI SDK.

## 18. Future audio transcription integration

`ingestion/sources.py` defines a `Transcriber` interface and an `AudioSource` that routes `transcribe()` output into the exact same pipeline. Implement the interface (e.g. faster-whisper + pyannote diarization) and pass it to `AudioSource`; no other module changes. Diarized speaker names flow straight into owner extraction.

## Remaining limitations

- The grounding check proves *quotation*, not *correct interpretation* (mitigated by the visible evidence column).
- `all-MiniLM-L6-v2` is a small model; larger models or a cross-encoder reranker would improve long, technical meetings.
- BM25 is rebuilt in-memory per query over the current chunks; fine for prototype scale, but a persisted inverted index would be needed at scale.
- Embeddings are rebuilt only when a new meeting is summarised; edited transcripts are not re-indexed (edits to summaries don't touch vectors).
- SQLite is a single-file store; move to Postgres/pgvector by changing `DATABASE_URL` and swapping the embedder/vector store behind their interfaces.

