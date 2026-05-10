"""Ingest 10-K filing passages into ChromaDB.

Each row of virattt/financial-qa-10K has:
  - question (str)
  - answer (str)        <- ground truth
  - context (str)       <- the source passage from the 10-K
  - ticker (str)        <- e.g. NVDA, AAPL
  - filing (str)        <- e.g. 10-K 2023

We treat all unique `context` passages as the document corpus.
To swap in YOUR docs: replace `load_corpus()` with anything that yields
{"text": str, "source": str, "metadata": dict} records.
"""
import os
import shutil
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import chromadb
from tqdm import tqdm

import config


def load_corpus():
    """Yield (text, source, metadata) tuples. Swap this for your own docs."""
    ds = load_dataset(config.DATASET, split="train")
    if config.MAX_CORPUS_DOCS:
        ds = ds.select(range(min(config.MAX_CORPUS_DOCS, len(ds))))

    seen = set()
    for row in ds:
        ctx = row["context"].strip()
        if not ctx or ctx in seen:
            continue
        seen.add(ctx)
        source = f"{row['ticker']} {row['filing']}"
        yield ctx, source, {"ticker": row["ticker"], "filing": row["filing"]}


def main():
    # Reset index for clean ingest
    if os.path.exists(config.INDEX_DIR):
        shutil.rmtree(config.INDEX_DIR)

    print(f"Loading embedder: {config.EMBED_MODEL}")
    embedder = SentenceTransformer(config.EMBED_MODEL)

    print("Setting up Chroma...")
    client = chromadb.PersistentClient(path=config.INDEX_DIR)
    coll = client.create_collection("docs", metadata={"hnsw:space": "cosine"})

    print(f"Streaming corpus from {config.DATASET}...")
    docs = list(load_corpus())
    print(f"Found {len(docs)} unique passages.")

    batch_size = 64
    for i in tqdm(range(0, len(docs), batch_size), desc="Embedding + indexing"):
        batch = docs[i : i + batch_size]
        texts = [d[0] for d in batch]
        sources = [d[1] for d in batch]
        metas = [{"source": s, **m} for (_, s, m) in batch]
        ids = [f"chunk_{i + j}" for j in range(len(batch))]
        embeds = embedder.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        ).tolist()
        coll.add(ids=ids, documents=texts, metadatas=metas, embeddings=embeds)

    print(f"\n✅ Indexed {coll.count()} passages to {config.INDEX_DIR}/")


if __name__ == "__main__":
    main()