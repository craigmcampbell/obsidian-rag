"""
ingest.py — Index your Obsidian vault into ChromaDB

Usage:
    python ingest.py --vault /path/to/your/vault
    python ingest.py --vault /path/to/your/vault --reset   # wipe + re-index

Dependencies:
    pip install chromadb sentence-transformers
"""

import argparse
import hashlib
import re
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

# ── Config ────────────────────────────────────────────────────────────────────

CHROMA_PATH = "./chroma_db"        # where the vector DB is stored on disk
COLLECTION  = "obsidian_vault"
MODEL_NAME  = "all-mpnet-base-v2"  # fast, good quality, ~80MB download on first run

CHUNK_SIZE    = 512   # characters per chunk
CHUNK_OVERLAP = 64    # overlap between consecutive chunks

# ── Helpers ───────────────────────────────────────────────────────────────────

def iter_markdown_files(vault_path: Path):
    """Yield all .md files under vault_path, skipping hidden dirs."""
    for path in vault_path.rglob("*.md"):
        if any(part.startswith(".") for part in path.parts):
            continue
        yield path


def clean_markdown(text: str) -> str:
    """Strip frontmatter and reduce noise while keeping readable content."""
    # Remove YAML frontmatter
    text = re.sub(r"^---\n.*?\n---\n", "", text, flags=re.DOTALL)
    # Remove Obsidian internal links but keep the display text: [[Note|alias]] → alias
    text = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    # Remove image embeds
    text = re.sub(r"!\[.*?\]\(.*?\)", "", text)
    # Normalize checklist items to readable text
    text = re.sub(r"^- \[ \] (.+)$", r"(open) \1", text, flags=re.MULTILINE)
    text = re.sub(r"^- \[x\] (.+)$", r"(done) \1", text, flags=re.MULTILINE)
    # Collapse excessive whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """Split text into overlapping character-level chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return chunks


def stable_id(file_path: Path, chunk_index: int) -> str:
    """Deterministic ID so re-runs can upsert cleanly."""
    key = f"{file_path}::{chunk_index}"
    return hashlib.md5(key.encode()).hexdigest()


# ── Main ──────────────────────────────────────────────────────────────────────

def ingest(vault_path: Path, reset: bool = False):
    print(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    client = chromadb.PersistentClient(path=CHROMA_PATH)

    if reset:
        print("Resetting collection...")
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )

    md_files = list(iter_markdown_files(vault_path))
    print(f"Found {len(md_files)} markdown files in {vault_path}")

    total_chunks = 0

    for md_file in md_files:
        raw = md_file.read_text(encoding="utf-8", errors="ignore")
        text = clean_markdown(raw)

        if not text:
            continue

        chunks = chunk_text(text)
        rel_path = str(md_file.relative_to(vault_path))
        note_title = md_file.stem  # filename without .md extension

        ids        = [stable_id(md_file, i) for i in range(len(chunks))]
        metadatas  = [{"source": rel_path, "chunk": i} for i in range(len(chunks))]

        # Prefix each chunk with the note title so title-based queries match reliably
        titled_chunks = [f"Note: {note_title}\n\n{chunk}" for chunk in chunks]
        embeddings = model.encode(titled_chunks, show_progress_bar=False).tolist()

        collection.upsert(
            ids=ids,
            documents=titled_chunks,  # store with title prefix so Claude sees it too
            embeddings=embeddings,
            metadatas=metadatas,
        )

        total_chunks += len(chunks)
        print(f"  ✓ {rel_path} ({len(chunks)} chunks)")

    print(f"\nDone. {total_chunks} chunks indexed into {CHROMA_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index an Obsidian vault into ChromaDB")
    parser.add_argument("--vault", required=True, help="Path to your Obsidian vault")
    parser.add_argument("--reset", action="store_true", help="Wipe the DB before indexing")
    args = parser.parse_args()

    vault = Path(args.vault).expanduser().resolve()
    if not vault.exists():
        raise SystemExit(f"Vault not found: {vault}")

    ingest(vault, reset=args.reset)