# Obsidian RAG

## What this is (and why it’s here)

**What it does.** This is a **local-first RAG stack** for an [Obsidian](https://obsidian.md/) vault. Markdown is cleaned and split into chunks, embedded with [Sentence Transformers](https://www.sbert.net/) (default: `all-mpnet-base-v2`), and stored in **[ChromaDB](https://www.trychroma.com/)** with note path and frontmatter as metadata. A **FastAPI** service exposes `/query`: it uses **Anthropic Claude** to turn a natural-language question into a structured Chroma filter plus a clean search string, retrieves the top matching chunks, then asks Claude again for an answer **grounded in those sources** (with citations). An optional **Obsidian plugin** (“Vault RAG”) adds a side panel that calls the same API—so you can use curl, a script, or the editor UI.

**Why it exists.** Personal notes are a private knowledge base; this keeps **indexing and vectors on your machine** (or a host you control via Docker), limits what leaves the box to **the current question and retrieved snippets** for the LLM, and demonstrates an end-to-end pattern: **ingest → vector store → metadata-aware retrieval → RAG response**, wired to a real product (Obsidian) instead of a notebook-only demo.

**How to run it (30-second version).** Python 3.10+, install deps from `requirements.txt`, copy `.env.sample` to `.env`, set `ANTHROPIC_API_KEY`, point ingest at your vault, start the API server. Exact commands are in **[Quick start (local Python)](#quick-start-local-python)** below; Docker Compose and the file watcher are documented further down.

### Architecture

```mermaid
flowchart LR
  subgraph ingest [Ingest pipeline]
    V[Markdown vault] --> I[Clean, chunk, embed]
    I --> C[(ChromaDB)]
  end
  subgraph query [Query pipeline]
    U[Question] --> S[FastAPI /query]
    S --> F[Claude: metadata filter + search text]
    F --> C
    C --> R[Top-k chunks + context]
    R --> A[Claude: grounded answer]
    A --> O[Answer + sources]
  end
  P[Obsidian plugin] --> S
  W[Optional watcher] --> I
```

1. **Ingest** (`rag/ingest.py`) walks the vault, normalizes frontmatter for consistent Chroma `where` filters, and upserts chunks with deterministic IDs.
2. **Store** Chroma holds dense vectors and metadata; you can use embedded SQLite (`CHROMA_PATH`) or the Compose-hosted Chroma service.
3. **Query** (`rag/server.py`) is a small orchestration layer: LLM-assisted retrieval, then RAG completion; CORS is set up for Obsidian’s `app://` origin.
4. **Plugin** (`obsidian-plugin/`) is a desktop-only side view: configurable server URL and `top_k`, displays the answer and source chunks.

Everything after the next horizontal rule is the **operator / developer reference** (config tables, Taskfile, API examples, troubleshooting).

---

## Quick start (local Python)

### Prereqs

- Python 3.10+ (3.11 recommended)
- [Task](https://taskfile.dev/installation/) optional (`task`)
- Anthropic API key

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

Copy env file:

```bash
cp .env.sample .env
```

Set at minimum:

```env
ANTHROPIC_API_KEY=sk-ant-...
```

Then run:

```bash
task ingest
task server
```

Or without Task:

```bash
python rag/ingest.py --vault /absolute/path/to/vault
uvicorn rag/server:app --host 127.0.0.1 --port 8000 --reload
```

---

## What changed recently

- Script paths are namespaced under `rag/` (for example `rag/server.py`, `rag/ingest.py`, `rag/watcher.py`).
- Default embedding model is now `all-mpnet-base-v2`.
- Query flow now includes LLM-based metadata filter extraction before vector search.
- Ingest now normalizes frontmatter keys across the vault so Chroma filters work reliably.
- Docker Compose includes three services: `chromadb`, `server`, `watcher`.
- Added `task ingest-docker` to ingest against Chroma running on `localhost:8001`.

---

## Configuration

Environment variables are loaded from `.env` (server) and/or shell env.

| Variable | Purpose | Default |
|---|---|---|
| `ANTHROPIC_API_KEY` | Claude API key (required for `/query`) | none |
| `CHROMA_HOST` | Chroma host (set for remote/docker Chroma) | empty (use local persistent DB) |
| `CHROMA_PORT` | Chroma port | `8000` |
| `CHROMA_PATH` | local persistent Chroma path | `./chroma_db` |
| `COLLECTION` | collection name | `obsidian_vault` |
| `MODEL_NAME` | embedding model | `all-mpnet-base-v2` |
| `CHUNK_SIZE` | chunk size (chars) | `512` |
| `CHUNK_OVERLAP` | chunk overlap (chars) | `64` |
| `CLAUDE_MODEL` | response/filter extraction model | `claude-sonnet-4-6` |
| `TOP_K` | default retrieval chunks | `5` |
| `MAX_TOKENS` | Claude output cap | `1024` |
| `VAULT_PATH` | docker watcher mount source | none |

---

## Components

### `rag/ingest.py`

- Recursively indexes all `*.md` files (skips hidden paths).
- Parses frontmatter and preserves keys as chunk metadata.
- Fills missing frontmatter keys with empty strings across all chunks (important for Chroma `where` filters).
- Cleans markdown (`[[wikilinks]]`, checkboxes, image embeds, spacing).
- Chunks text with overlap and upserts deterministic IDs.

```bash
python rag/ingest.py --vault /path/to/vault
python rag/ingest.py --vault /path/to/vault --reset
```

### `rag/server.py`

- FastAPI endpoints:
  - `GET /health`
  - `POST /query`
- `POST /query` flow:
  1. Use Claude to extract structured metadata filters (`where`) + cleaned `search_query`.
  2. Embed cleaned query.
  3. Query Chroma (retry without filters if filtered query fails).
  4. Build context from matched note chunks.
  5. Call Claude for final answer.
  6. Return answer + source chunks.
- CORS allows `app://obsidian.md`, `http://localhost`, `http://127.0.0.1`.

Example request:

```json
{
  "query": "What books did I finish in 2025?",
  "top_k": 5
}
```

### `rag/watcher.py`

- Watches vault changes and incrementally re-indexes markdown files.
- Handles create/modify/delete/move with debounce.
- Deletes stale chunks before re-upserting changed files.

```bash
python rag/watcher.py --vault /path/to/vault
```

---

## Taskfile shortcuts

`Taskfile.yml` defaults `VAULT=./vault`.

| Task | Command |
|---|---|
| `task ingest` | `python rag/ingest.py --vault "{{.VAULT}}"` |
| `task ingest-reset` | `python rag/ingest.py --vault "{{.VAULT}}" --reset` |
| `task ingest-docker` | `CHROMA_HOST=localhost CHROMA_PORT=8001 python rag/ingest.py --vault "{{.VAULT}}"` |
| `task server` | `uvicorn rag/server:app --host 127.0.0.1 --port 8000 --reload` |
| `task copy-plugin` | copy plugin build artifacts into vault plugin folder |

Override vault:

```bash
task VAULT=/absolute/path/to/vault ingest
```

---

## Docker Compose workflow

`docker-compose.yml` runs:
- `chromadb` on `127.0.0.1:8001`
- `server` on `127.0.0.1:8000`
- `watcher` with read-only vault mount

Usage:

```bash
# in .env:
# ANTHROPIC_API_KEY=...
# VAULT_PATH=/absolute/path/to/your/obsidian/vault

docker compose up --build
```

Notes:
- `server` and `watcher` share `./model_cache` for embedding model reuse.
- In Docker mode, services talk to Chroma via `CHROMA_HOST=chromadb`.

---

## API examples

Health check:

```bash
curl -s http://127.0.0.1:8000/health | jq
```

Basic query:

```bash
curl -s -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What did I learn about recursion?",
    "top_k": 5
  }' | jq
```

Query likely to trigger metadata filter extraction:

```bash
curl -s -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What books did I finish in 2025?",
    "top_k": 5
  }' | jq
```

Without `jq`:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query":"Summarize my notes on vector databases","top_k":5}'
```

---

## Troubleshooting

- Missing API key: set `ANTHROPIC_API_KEY` in `.env`.
- No results: run fresh ingest (`task ingest-reset` or `python rag/ingest.py --vault ... --reset`).
- Slow first startup: sentence-transformer model download is expected.
- Chroma connection issues: verify `CHROMA_HOST` / `CHROMA_PORT` and whether you are using local (`CHROMA_PATH`) vs docker/remote mode.
