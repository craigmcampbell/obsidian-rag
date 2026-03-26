"""
server.py — FastAPI RAG server for Obsidian vault

Usage:
    uvicorn server:app --host 127.0.0.1 --port 8000 --reload

Dependencies:
    pip install fastapi uvicorn chromadb sentence-transformers anthropic
"""

import os
from pathlib import Path

import chromadb
import anthropic
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# ── Config ────────────────────────────────────────────────────────────────────

CHROMA_PATH   = "./chroma_db"
COLLECTION    = "obsidian_vault"
MODEL_NAME    = "all-mpnet-base-v2"
CLAUDE_MODEL  = "claude-sonnet-4-6"

TOP_K         = 20       # number of chunks to retrieve
MAX_TOKENS    = 1024    # max tokens in Claude's response

SYSTEM_PROMPT = """You are a helpful assistant with access to the user's personal Obsidian notes.
Answer questions using the provided context from their notes.
If the context doesn't contain enough information to answer, say so clearly — do not make things up.
When relevant, mention which note(s) the information came from."""

# ── Startup ───────────────────────────────────────────────────────────────────

# Load variables from a project-local `.env` file.
# This lets you run `uvicorn server:app ...` without manually exporting keys.
_BASE_DIR = Path(__file__).resolve().parent
load_dotenv(_BASE_DIR / ".env")

app = FastAPI(title="Obsidian RAG Server")

# Allow requests from Obsidian (which runs as a local app)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["app://obsidian.md", "http://localhost", "http://127.0.0.1"],
    allow_methods=["*"],
    allow_headers=["*"],
)

print(f"Loading embedding model: {MODEL_NAME}")
embedder = SentenceTransformer(MODEL_NAME)

chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(
    name=COLLECTION,
    metadata={"hnsw:space": "cosine"},
)

_anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
if not _anthropic_api_key:
    raise RuntimeError(
        "Missing ANTHROPIC_API_KEY. Set it in your shell or in the project's .env file."
    )
claude = anthropic.Anthropic(api_key=_anthropic_api_key)

print(f"Server ready. Collection has {collection.count()} chunks indexed.")

# ── Schema ────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str
    top_k: int = TOP_K

class SourceChunk(BaseModel):
    source: str
    chunk: int
    text: str
    distance: float

class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]

# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status": "ok",
        "chunks_indexed": collection.count(),
        "model": CLAUDE_MODEL,
    }


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    # 1. Embed the query
    query_embedding = embedder.encode(req.query).tolist()

    # 2. Retrieve top-k chunks from ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=req.top_k,
        include=["documents", "metadatas", "distances"],
    )

    docs      = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    if not docs:
        raise HTTPException(status_code=404, detail="No relevant notes found")

    # 3. Build context block for Claude
    context_parts = []
    for i, (doc, meta) in enumerate(zip(docs, metadatas)):
        context_parts.append(f"[{i+1}] From '{meta['source']}':\n{doc}")
    context = "\n\n---\n\n".join(context_parts)

    user_message = f"""Context from my notes:

{context}

---

Question: {req.query}"""

    # 4. Call Claude
    response = claude.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    answer = response.content[0].text

    # 5. Return answer + sources
    sources = [
        SourceChunk(
            source=meta["source"],
            chunk=meta["chunk"],
            text=doc,
            distance=round(dist, 4),
        )
        for doc, meta, dist in zip(docs, metadatas, distances)
    ]

    return QueryResponse(answer=answer, sources=sources)