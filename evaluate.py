"""Eval runner. LLM-as-judge for four metrics:

  - faithfulness:       answer is grounded in retrieved context (no hallucination)
  - answer_relevance:   answer addresses the question
  - context_relevance:  retrieved chunks are actually relevant to the question
  - gt_match:           generated answer agrees with ground truth

Outputs JSON to data/eval_results.json which the dashboard reads.
"""
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datasets import load_dataset
from ollama import Client
from tqdm import tqdm

import rag
import config


# ---------- Judge prompts ----------

JUDGE_FAITHFULNESS = """Evaluate FAITHFULNESS: is every factual claim in the answer supported by the context?

- 1.0 = fully supported, no hallucination
- 0.5 = partially supported (some claims unsupported)
- 0.0 = contradicts context or invents facts not in context

Context:
{context}

Answer:
{answer}

Output ONLY valid JSON: {{"score": <float 0..1>, "reasoning": "<one short sentence>"}}"""

JUDGE_RELEVANCE = """Evaluate ANSWER RELEVANCE: does the answer directly address the question asked?

- 1.0 = directly addresses the question
- 0.5 = partially on-topic but misses the point
- 0.0 = off-topic or non-answer

Question: {question}

Answer: {answer}

Output ONLY valid JSON: {{"score": <float 0..1>, "reasoning": "<one short sentence>"}}"""

JUDGE_CONTEXT = """Evaluate CONTEXT RELEVANCE: what fraction of the retrieved chunks are actually useful for answering the question?

Question: {question}

Retrieved chunks:
{context}

- 1.0 = all chunks are relevant
- 0.5 = about half relevant
- 0.0 = none relevant

Output ONLY valid JSON: {{"score": <float 0..1>, "reasoning": "<one short sentence>"}}"""

JUDGE_GT_MATCH = """Compare the generated answer against the ground-truth answer for the same question.

Question: {question}

Ground truth: {gt}

Generated answer: {answer}

- 1.0 = generated captures the same key facts (wording can differ)
- 0.5 = partially correct or missing details
- 0.0 = wrong, missing, or contradicting

Output ONLY valid JSON: {{"score": <float 0..1>, "reasoning": "<one short sentence>"}}"""


# ---------- Judge runner ----------

_client = None


def get_client():
    global _client
    if _client is None:
        _client = Client(host=config.OLLAMA_HOST)
    return _client


def _parse_json(text: str) -> dict:
    """Extract JSON from judge output, tolerating fences and stray prose."""
    text = text.strip()
    # Strip markdown fences
    if text.startswith("```"):
        m = re.search(r"```(?:json)?\s*(.+?)\s*```", text, re.DOTALL)
        if m:
            text = m.group(1)
    # Find first JSON object
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        text = m.group(0)
    try:
        return json.loads(text)
    except Exception as e:
        return {"score": 0.0, "reasoning": f"parse error: {e}"}


def judge(prompt: str) -> dict:
    response = get_client().chat(
        model=config.JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format="json",  # Ollama JSON mode: forces valid JSON output
        options={"num_predict": 300, "temperature": 0.0},
    )
    return _parse_json(response["message"]["content"])


# ---------- Eval one row ----------

def eval_one(row: dict) -> dict:
    question = row["question"]
    gt = row.get("answer", "")

    # Run RAG
    result = rag.answer(question)
    ans = result["answer"]
    ctx = result["context_str"]

    # Four judge calls (independent, so we could parallelize per-row too)
    faith = judge(JUDGE_FAITHFULNESS.format(context=ctx, answer=ans))
    relev = judge(JUDGE_RELEVANCE.format(question=question, answer=ans))
    ctx_rel = judge(JUDGE_CONTEXT.format(question=question, context=ctx))
    gt_match = (
        judge(JUDGE_GT_MATCH.format(question=question, gt=gt, answer=ans))
        if gt
        else {"score": None, "reasoning": "no ground truth"}
    )

    return {
        "question": question,
        "ground_truth": gt,
        "answer": ans,
        "chunks": [
            {"source": c["source"], "score": c["score"], "text": c["text"][:300]}
            for c in result["chunks"]
        ],
        "faithfulness": faith,
        "answer_relevance": relev,
        "context_relevance": ctx_rel,
        "gt_match": gt_match,
    }


# ---------- Main ----------

def run_eval(n: int = None, parallel: int = None):
    n = n or config.EVAL_N
    parallel = parallel or config.EVAL_PARALLEL

    print(f"Loading eval set from {config.DATASET}...")
    ds = load_dataset(config.DATASET, split="train")
    # Sample from the END of the dataset so eval queries are less likely
    # to have their gold context in the indexed prefix (more realistic).
    ds = ds.select(range(max(0, len(ds) - n), len(ds)))
    rows = list(ds)
    print(f"Evaluating {len(rows)} queries with {parallel}-way parallelism...\n")

    results = [None] * len(rows)
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futures = {ex.submit(eval_one, row): i for i, row in enumerate(rows)}
        for fut in tqdm(as_completed(futures), total=len(rows), desc="Eval"):
            i = futures[fut]
            try:
                results[i] = fut.result()
            except Exception as e:
                results[i] = {"error": str(e), "question": rows[i]["question"]}

    results = [r for r in results if r and "error" not in r]

    os.makedirs(os.path.dirname(config.EVAL_RESULTS), exist_ok=True)
    with open(config.EVAL_RESULTS, "w") as f:
        json.dump(results, f, indent=2)

    # Summary
    def avg(key):
        scores = [r[key]["score"] for r in results if r[key]["score"] is not None]
        return sum(scores) / len(scores) if scores else 0.0

    print(f"\n=== Results over {len(results)} queries ===")
    print(f"  Faithfulness:      {avg('faithfulness'):.3f}")
    print(f"  Answer relevance:  {avg('answer_relevance'):.3f}")
    print(f"  Context relevance: {avg('context_relevance'):.3f}")
    print(f"  GT match:          {avg('gt_match'):.3f}")
    print(f"\nResults saved to {config.EVAL_RESULTS}")
    print("Run `streamlit run app.py` to see the dashboard.")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else config.EVAL_N
    run_eval(n)