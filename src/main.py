"""
embeddings-semantic-search
The RETRIEVAL half of RAG — no LLM involved.

Embeds short documents with a local sentence-transformers model, stores the
vectors in ChromaDB, and answers natural-language queries by semantic
similarity (meaning), not keyword matching.

Run:
    python src/main.py
    python src/main.py "how do I expose a pod to traffic?"
"""

import sys
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

DATA = Path(__file__).resolve().parent.parent / "data" / "docs.txt"
MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 3


def load_docs():
    return [ln.strip() for ln in DATA.read_text().splitlines() if ln.strip()]


def build_index(docs, model):
    client = chromadb.Client()
    collection = client.create_collection(name="docs")
    embeddings = model.encode(docs).tolist()
    collection.add(
        ids=[f"doc-{i}" for i in range(len(docs))],
        documents=docs,
        embeddings=embeddings,
    )
    return collection


def search(collection, model, query, k=TOP_K):
    q_emb = model.encode([query]).tolist()
    res = collection.query(query_embeddings=q_emb, n_results=k)
    return list(zip(res["documents"][0], res["distances"][0]))


def show(query, results):
    print(f"\nQuery: {query}")
    for rank, (doc, dist) in enumerate(results, 1):
        print(f"  {rank}. (dist {dist:.3f}) {doc}")


def main():
    print(f"Loading embedding model '{MODEL_NAME}' (first run downloads it)...")
    model = SentenceTransformer(MODEL_NAME)

    docs = load_docs()
    print(f"Indexing {len(docs)} documents...")
    collection = build_index(docs, model)

    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        show(query, search(collection, model, query))
        return

    examples = [
        "how do I give my pods a stable address?",
        "my container keeps restarting over and over",
        "scale replicas automatically under load",
        "store a database password safely",
    ]
    for q in examples:
        show(q, search(collection, model, q))

    print("\nNote: queries match by MEANING, not shared keywords — that's the")
    print("point of embeddings. Project 4 adds an LLM on top to turn these")
    print("retrieved snippets into grounded answers (RAG).")


if __name__ == "__main__":
    main()
