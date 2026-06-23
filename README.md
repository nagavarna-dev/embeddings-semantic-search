# embeddings-semantic-search

The **retrieval half of RAG**, with no LLM involved. Documents are embedded with
a local sentence-transformers model, stored in **ChromaDB**, and queried by
**semantic similarity** — matching on meaning, not shared keywords.

## Why this project exists

Project **3 of 7** toward an **AI Kubernetes Troubleshooting Copilot**. RAG has
two halves: retrieve relevant context, then generate an answer from it. Most RAG
failures are actually retrieval failures — the model was handed the wrong
context. This project isolates retrieval so its quality can be inspected on its
own, before any LLM is layered on top.

There is **no API key and no LLM call** in the core logic — the embedding model
runs locally. This is the lowest-risk project in the sequence.

Maps to the tracker: **Skill #8 (Embeddings)**, **#9 (ChromaDB)**,
**#10 (Chunking)**.

## What it demonstrates

- Turning text into vector embeddings with a local model (all-MiniLM-L6-v2)
- Storing and querying vectors in ChromaDB
- Semantic search: queries phrased in different words than the docs still match
  the right document by meaning
- Reading similarity distances (lower = closer) to judge retrieval quality

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

First run downloads the embedding model (~90 MB) from Hugging Face and caches it
locally; later runs are offline and fast. Needs internet only that first time.

## Run

```bash
python src/main.py
python src/main.py "how do I expose a pod to traffic?"
```

## Files

- data/docs.txt — one short Kubernetes fact per line (the corpus)
- src/main.py — embed, index, query

## What's next

Project 4 — minimal-rag: combine this retriever with the Groq LLM from project 2
to produce grounded, cited answers (retrieve -> augment -> generate).
