"""RAG pipeline: retrieve top-k passages, generate grounded answer with citations."""
from functools import lru_cache
from sentence_transformers import SentenceTransformer
import chromadb
from ollama import Client

import config


@lru_cache(maxsize=1)
def get_embedder():
    return SentenceTransformer(config.EMBED_MODEL)


@lru_cache(maxsize=1)
def get_collection():
    client = chromadb.PersistentClient(path=config.INDEX_DIR)
    return client.get_collection("docs")


@lru_cache(maxsize=1)
def get_client():
    return Client(host=config.OLLAMA_HOST)


def retrieve(query: str, k: int = None):
    """Return top-k passages with cosine similarity scores."""
    k = k or config.TOP_K
    qvec = get_embedder().encode(
        [query], normalize_embeddings=True, show_progress_bar=False
    ).tolist()
    res = get_collection().query(query_embeddings=qvec, n_results=k)
    return [
        {
            "id": res["ids"][0][i],
            "text": res["documents"][0][i],
            "source": res["metadatas"][0][i].get("source", "unknown"),
            "score": 1.0 - res["distances"][0][i],  # cosine similarity
        }
        for i in range(len(res["ids"][0]))
    ]


SYSTEM_PROMPT = """You are a knowledge assistant answering questions over internal corporate filings (10-Ks).

Rules — follow strictly:
1. Answer ONLY using facts from the provided context chunks.
2. Cite every factual claim with chunk markers like [#1], [#2]. Multiple chunks: [#1][#3].
3. If the context doesn't contain enough to answer, say so explicitly. Do NOT guess.
4. Be concise: 1-4 sentences for most questions.
5. Quote numbers and proper nouns exactly as they appear in the context."""


def format_context(chunks):
    return "\n\n".join(
        f"[#{i + 1}] (source: {c['source']})\n{c['text']}"
        for i, c in enumerate(chunks)
    )


def answer(query: str, k: int = None) -> dict:
    """Run the full pipeline: retrieve, generate, return everything for inspection."""
    chunks = retrieve(query, k)
    context_str = format_context(chunks)

    response = get_client().chat(
        model=config.GENERATOR_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context_str}\n\nQuestion: {query}",
            },
        ],
        options={"num_predict": 1024, "temperature": 0.2},
    )

    return {
        "query": query,
        "answer": response["message"]["content"],
        "chunks": chunks,
        "context_str": context_str,
    }


if __name__ == "__main__":
    # Smoke test
    import sys
    q = " ".join(sys.argv[1:]) or "What was NVIDIA's data center revenue in 2023?"
    result = answer(q)
    print(f"\nQ: {q}\n")
    print(f"A: {result['answer']}\n")
    print("Retrieved:")
    for i, c in enumerate(result["chunks"]):
        print(f"  [#{i+1}] {c['source']} (score={c['score']:.3f})")