"""Ask questions against the ingested Chroma store. Retrieval with Voyage, answers from Claude."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import chromadb
import voyageai
from anthropic import Anthropic
from dotenv import load_dotenv

CHROMA_DIR = Path(__file__).parent / "chroma"
COLLECTION_NAME = "rag_docs"
EMBED_MODEL = "voyage-3-lite"
CLAUDE_MODEL = "claude-opus-4-7"
TOP_K = 5

SYSTEM_PROMPT = (
    "You are a precise assistant answering questions from the provided context. "
    "Use only the context to answer. If the answer is not in the context, say so plainly. "
    "Cite sources inline as (source, page)."
)


def retrieve(question: str, k: int) -> list[dict]:
    voyage = voyageai.Client()
    query_emb = voyage.embed([question], model=EMBED_MODEL, input_type="query").embeddings[0]

    chroma = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = chroma.get_collection(name=COLLECTION_NAME)
    result = collection.query(query_embeddings=[query_emb], n_results=k)

    hits: list[dict] = []
    for doc, meta, dist in zip(result["documents"][0], result["metadatas"][0], result["distances"][0]):
        hits.append({"text": doc, "source": meta.get("source", "?"), "page": meta.get("page", "?"), "distance": dist})
    return hits


def build_context(hits: list[dict]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        blocks.append(f"[{i}] source={h['source']} page={h['page']}\n{h['text']}")
    return "\n\n---\n\n".join(blocks)


def answer(question: str, k: int = TOP_K) -> tuple[str, list[dict]]:
    hits = retrieve(question, k)
    context = build_context(hits)

    client = Anthropic()
    message = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            }
        ],
    )
    text = "".join(block.text for block in message.content if block.type == "text")
    return text, hits


def repl() -> None:
    print("RAG chatbot ready. Type a question, or 'exit' to quit.\n")
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            return
        reply, hits = answer(q)
        print(f"\n{reply}\n")
        print("Sources:")
        for h in hits:
            print(f"  - {h['source']} p.{h['page']} (distance={h['distance']:.3f})")
        print()


def main() -> None:
    load_dotenv()
    missing = [k for k in ("VOYAGE_API_KEY", "ANTHROPIC_API_KEY") if not os.getenv(k)]
    if missing:
        raise SystemExit(f"Missing env vars: {', '.join(missing)}. Add them to your .env file.")
    if not CHROMA_DIR.exists():
        raise SystemExit(f"No vector store at {CHROMA_DIR}. Run create_database.py first.")

    parser = argparse.ArgumentParser(description="Query the RAG store.")
    parser.add_argument("question", nargs="*", help="Question to answer. If omitted, starts a REPL.")
    parser.add_argument("-k", type=int, default=TOP_K, help="Number of chunks to retrieve.")
    args = parser.parse_args()

    if not args.question:
        repl()
        return

    q = " ".join(args.question)
    reply, hits = answer(q, k=args.k)
    print(reply)
    print("\nSources:", file=sys.stderr)
    for h in hits:
        print(f"  - {h['source']} p.{h['page']} (distance={h['distance']:.3f})", file=sys.stderr)


if __name__ == "__main__":
    main()
