"""Ingest PDFs/MD/TXT from data/ into a Chroma vector store using Voyage AI embeddings."""

from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path

import chromadb
import voyageai
from dotenv import load_dotenv
from pypdf import PdfReader

DATA_DIR = Path(__file__).parent / "data"
CHROMA_DIR = Path(__file__).parent / "chroma"
COLLECTION_NAME = "rag_docs"
EMBED_MODEL = "voyage-3-lite"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
# Free Voyage tier: 3 RPM, 10K TPM (rolling 60s window).
# 10 chunks * ~250 tokens = ~2.5K tokens/batch. 3 batches per minute = ~7.5K tokens/min, under 10K.
EMBED_BATCH = 10
EMBED_SLEEP_SECONDS = 22
RATE_LIMIT_RETRIES = 5

SUPPORTED_EXTS = (".pdf", ".md", ".txt")


def load_pdf_pages(pdf_path: Path) -> list[tuple[str, int]]:
    """Return (page_text, page_number) tuples for each non-empty page."""
    reader = PdfReader(str(pdf_path))
    pages: list[tuple[str, int]] = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((text, i))
    return pages


def load_text_file(path: Path) -> list[tuple[str, int]]:
    """Return a single (text, 1) tuple for plain-text/markdown files (no page concept)."""
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    return [(text, 1)] if text else []


def load_document(path: Path) -> list[tuple[str, int]]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return load_pdf_pages(path)
    if ext in {".md", ".txt"}:
        return load_text_file(path)
    raise ValueError(f"Unsupported extension: {path.suffix}")


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping windows on paragraph/sentence-ish boundaries."""
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            window = text[start:end]
            for sep in ("\n\n", "\n", ". ", " "):
                idx = window.rfind(sep)
                if idx != -1 and idx > chunk_size * 0.5:
                    end = start + idx + len(sep)
                    break
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


def build_chunks() -> list[dict]:
    files = sorted(p for p in DATA_DIR.iterdir() if p.suffix.lower() in SUPPORTED_EXTS)
    if not files:
        raise SystemExit(
            f"No supported files found in {DATA_DIR}. "
            f"Drop {', '.join(SUPPORTED_EXTS)} files in there and re-run."
        )

    records: list[dict] = []
    for path in files:
        print(f"Reading {path.name}...")
        for page_text, page_no in load_document(path):
            for j, chunk in enumerate(split_text(page_text, CHUNK_SIZE, CHUNK_OVERLAP)):
                records.append(
                    {
                        "id": f"{path.stem}-p{page_no}-c{j}",
                        "text": chunk,
                        "source": path.name,
                        "page": page_no,
                    }
                )
    print(f"Produced {len(records)} chunks from {len(files)} file(s).")
    return records


def embed_with_retry(client: voyageai.Client, texts: list[str]) -> list[list[float]]:
    for attempt in range(RATE_LIMIT_RETRIES):
        try:
            return client.embed(texts, model=EMBED_MODEL, input_type="document").embeddings
        except voyageai.error.RateLimitError:
            wait = 60 * (attempt + 1)
            print(f"  rate-limited, sleeping {wait}s before retry {attempt + 1}/{RATE_LIMIT_RETRIES}...")
            time.sleep(wait)
    raise SystemExit(
        "Voyage rate limit kept tripping. Add a payment method at "
        "https://dashboard.voyageai.com/ to lift the 3 RPM / 10K TPM cap."
    )


def embed_and_store(client: voyageai.Client, collection, records: list[dict]) -> None:
    existing = set(collection.get(include=[])["ids"])
    pending = [r for r in records if r["id"] not in existing]
    if not pending:
        print("Nothing to do — all chunks already embedded.")
        return
    if existing:
        print(f"Resuming: {len(existing)} chunks already in store, {len(pending)} to go.")

    total_batches = (len(pending) + EMBED_BATCH - 1) // EMBED_BATCH
    for batch_idx, i in enumerate(range(0, len(pending), EMBED_BATCH)):
        batch = pending[i : i + EMBED_BATCH]
        embeddings = embed_with_retry(client, [r["text"] for r in batch])
        collection.add(
            ids=[r["id"] for r in batch],
            documents=[r["text"] for r in batch],
            embeddings=embeddings,
            metadatas=[{"source": r["source"], "page": r["page"]} for r in batch],
        )
        print(f"  batch {batch_idx + 1}/{total_batches} done — store now has {collection.count()} chunks")
        if batch_idx < total_batches - 1:
            time.sleep(EMBED_SLEEP_SECONDS)


def main() -> None:
    load_dotenv()
    if not os.getenv("VOYAGE_API_KEY"):
        raise SystemExit("VOYAGE_API_KEY is not set. Add it to your .env file.")

    parser = argparse.ArgumentParser(description="Ingest data/ into the Chroma store.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Wipe the existing store before ingesting (otherwise resumes where it left off).",
    )
    args = parser.parse_args()

    if args.rebuild and CHROMA_DIR.exists():
        print(f"--rebuild: removing existing store at {CHROMA_DIR}")
        shutil.rmtree(CHROMA_DIR)

    records = build_chunks()
    voyage = voyageai.Client()
    chroma = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = chroma.get_or_create_collection(name=COLLECTION_NAME)
    embed_and_store(voyage, collection, records)
    print(f"Done. Store at {CHROMA_DIR} has {collection.count()} chunks.")


if __name__ == "__main__":
    main()
