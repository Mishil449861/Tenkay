# Knowledge Assistant

Ship-fast RAG over internal docs with a transparent eval dashboard. Built with Llama 3 (Ollama) + ChromaDB + Streamlit.

## What you get

- **Chat** over a real-market corpus (SEC 10-K filings) with inline citations and full retrieval transparency.
- **Eval dashboard** showing faithfulness, answer relevance, context relevance, and ground-truth match — with failure-mode drill-down and automated recommendations.
- **One-command swap** to your own docs (edit `load_corpus()` in `ingest.py`).

## Stack & choices

| Layer | Choice | Why |
|---|---|---|
| Corpus | `virattt/financial-qa-10K` | Real 10-K filings (NVDA, AAPL, MSFT…) with **gold contexts + ground-truth answers** — lets us score retrieval *and* generation honestly. |
| Embeddings | `BAAI/bge-small-en-v1.5` | Open, fast, strong-for-size. CPU-friendly. |
| Vector DB | ChromaDB (local persistent) | Zero infra; swap to pgvector/Pinecone when you scale. |
| Generator | `llama3` via Ollama | Local, free, no API key. |
| Judge | `llama3` via Ollama | Use `llama3:70b` if you can run it — bigger judge = more trustworthy scores. |
| UI | Streamlit | One file, ships in a minute. |

LLM-as-judge prompts are in `evaluate.py` — readable, tunable, and not buried in a framework.

## Quickstart

```bash
# 0. Make sure Ollama is running and the model is pulled
ollama serve &              # in another terminal if not already running
ollama pull llama3          # ~4.7 GB

# 1. Install Python deps
pip install -r requirements.txt

# 2. (Optional) configure host/model overrides
cp .env.example .env        # only needed if Ollama isn't on localhost:11434

# 3. Build the index (~3-5 min, embeds ~3000 passages — CPU is fine)
python ingest.py

# 4. Smoke test
python rag.py "What was NVIDIA's data center revenue?"

# 5. Run evals over 30 queries
#    (slow on 8B local — budget ~10-20 min depending on hardware)
python evaluate.py 30

# 6. Launch dashboard
streamlit run app.py
```

The dashboard has two tabs: **Chat** (with retrieval transparency in expanders) and **Eval Dashboard** (metrics, distributions, failure drill-down, and auto-recommendations).

## Swapping in your own docs

Open `ingest.py` and replace `load_corpus()`:

```python
def load_corpus():
    # Yield (text, source_label, metadata_dict) tuples
    for path in glob.glob("my_docs/*.md"):
        yield open(path).read(), path, {"path": path}
```

For evals over your own docs you need question/answer pairs. Two options:
1. Hand-write 30-50 golden Q&A pairs (highest signal).
2. Synthesize with Claude: prompt it with each doc and ask for 2-3 Q&A pairs, then hand-review.

Then update `evaluate.py` to load your pairs instead of the HF dataset.

## File map

```
rag-assistant/
├── config.py        # all knobs (models, top-k, paths)
├── ingest.py        # build vector index
├── rag.py           # retrieve + generate
├── evaluate.py      # LLM-as-judge eval runner
├── app.py           # Streamlit dashboard (chat + evals)
├── requirements.txt
└── data/
    └── eval_results.json   # written by evaluate.py, read by app.py
```

## What "good" looks like

Healthy targets on this corpus with Llama 3 8B (lower than frontier models — that's expected):
- Faithfulness: **0.75+** (anything lower = generator is hallucinating)
- Answer relevance: **0.80+**
- Context relevance: **0.70+** (retrieval is the usual ceiling; same regardless of LLM)
- GT match: **0.55+** (8B judges are noisier; use `llama3:70b` as judge to tighten this)

With `llama3:70b` (or swapping the judge to a frontier API model) you should expect ~0.10-0.15 lift on faithfulness and GT match. The dashboard's recommendations panel diagnoses which lever to pull when you fall short.

## Upgrade paths (in priority order)

1. **Bigger generator** — `ollama pull llama3:70b` and set `GENERATOR_MODEL=llama3:70b`. Biggest single quality jump if you have the VRAM.
2. **Bigger judge** — same for `JUDGE_MODEL`. Cheaper to run only at eval time.
3. **Add a reranker** — biggest jump for retrieval. `bge-reranker-base` runs on CPU.
4. **Hybrid search** — combine BM25 with dense for keyword-heavy queries (tickers, exact phrases).
5. **Query rewriting** — pass user query through the LLM to expand acronyms / decompose multi-hop questions before retrieval.
6. **Bigger embedder** — `bge-base-en-v1.5` for ~2x quality, 2x cost.
7. **Streaming responses** — Ollama's `chat(..., stream=True)` returns a generator; pipe to Streamlit's `st.write_stream`.
8. **CI on evals** — run `evaluate.py` on every change, fail PRs if metrics regress.