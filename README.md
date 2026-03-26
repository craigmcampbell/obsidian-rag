# Obsidian RAG

Local RAG pipeline: index Markdown notes into [ChromaDB](https://www.trychroma.com/), then answer questions with retrieval + [Anthropic](https://www.anthropic.com/) Claude. Embedding model: `all-MiniLM-L6-v2` (Sentence Transformers).

---

## First-time setup

### Prerequisites

- **Python** 3.10+ recommended (torch / sentence-transformers stack).
- **[Task](https://taskfile.dev/installation/)** (`task`) if you want to use `Taskfile.yml` shortcuts.
- An **Anthropic API key** for `/query`.

### 1. Clone and enter the repo

```bash
git clone <repository-url> obsidian-rag
cd obsidian-rag
```

### 2. Virtual environment and dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
pip install fastapi anthropic
```

`requirements.txt` pins the Chroma / embedding stack; **`server.py` also needs FastAPI and the Anthropic SDK**, so the second `pip install` line is required unless you add those packages to the file yourself.

### 3. Environment variables

```bash
cp env.sample .env
```

Edit `.env` and set:

```env
ANTHROPIC_API_KEY=sk-ant-...
```

The server loads `.env` from the project root via `python-dotenv`.

### 4. Vault path

- **Default for Task:** `Taskfile.yml` uses `VAULT: ./vault`. Put your Obsidian vault (or a symlink) at `./vault`, **or** override when running tasks, e.g. `task VAULT=/absolute/path/to/vault ingest`.
- **Direct scripts:** pass `--vault` to `ingest.py` (see below).

### 5. Index notes, then start the API

```bash
# Option A — Task
task ingest
task server

# Option B — raw commands
python ingest.py --vault /path/to/vault
uvicorn server:app --host 127.0.0.1 --port 8000 --reload
```

On first run, the embedding model downloads (on the order of ~80MB). Vector data is stored under `./chroma_db` (gitignored).

---

## `ingest.py`

Indexes **all `*.md` files** under the vault:

- **Skips** paths inside hidden directories (any path component starting with `.`).
- **Cleans** text: YAML frontmatter removed, `[[wikilinks]]` resolved to display text, image embeds stripped, extra blank lines collapsed.
- **Chunks** by character length (512 chars, 64 overlap), embeds with `all-MiniLM-L6-v2`, **upserts** into Chroma collection `obsidian_vault` with cosine space, persisted at `./chroma_db`.
- **IDs** are deterministic per file + chunk index so re-runs update cleanly.

```bash
python ingest.py --vault /path/to/vault
python ingest.py --vault /path/to/vault --reset   # delete collection then re-index
```

---

## `server.py`

FastAPI app that:

1. Loads the same Chroma collection and embedding model as ingest.
2. On **`POST /query`**, embeds the user question, retrieves `top_k` chunks (default 5), builds a context block with note paths, calls **Claude** (`claude-sonnet-4-6`), returns the answer plus source chunks (text, `source`, `chunk`, `distance`).
3. Exposes **`GET /health`** with `status`, `chunks_indexed`, and model name.

**Request body** (`POST /query`):

```json
{
  "query": "What did I write about X?",
  "top_k": 5
}
```

**CORS** allows Obsidian’s `app://obsidian.md` origin and localhost, for local/plugin clients.

If `ANTHROPIC_API_KEY` is missing, the process raises at import time.

---

## Taskfile (`task`)

Defined in `Taskfile.yml`:

| Task | What it does |
|------|----------------|
| `task ingest` | `python ingest.py --vault "{{.VAULT}}"` (default `VAULT`: `./vault`) |
| `task ingest-reset` | Same with `--reset` |
| `task server` | `uvicorn server:app --host 127.0.0.1 --port 8000 --reload` |
| `task copy-plugin` | Copies `./obsidian` plugin assets into the vault’s `.obsidian/plugins/` tree (companion to the optional Obsidian-side plugin; see that folder’s README if present) |

Override the vault path:

```bash
task VAULT=~/Notes/Obsidian ingest
```

---

## Troubleshooting

- **`RuntimeError: Missing ANTHROPIC_API_KEY`** — set the key in `.env` or the environment before starting uvicorn.
- **Empty or stale index** — run `ingest` again; use `--reset` or `task ingest-reset` for a full rebuild.
- **`ModuleNotFoundError` for `fastapi` or `anthropic`** — run `pip install fastapi anthropic`.
