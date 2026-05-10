"""Streamlit dashboard. Two tabs: Chat (with retrieval transparency) and Evals."""
import json
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import rag
import config

st.set_page_config(
    page_title="Knowledge Assistant",
    page_icon="📚",
    layout="wide",
)

st.title("📚 Knowledge Assistant")
st.caption(
    f"RAG over 10-K filings · embed: `{config.EMBED_MODEL}` · "
    f"generator: `{config.GENERATOR_MODEL}` · judge: `{config.JUDGE_MODEL}`"
)

tab_chat, tab_eval = st.tabs(["💬 Chat", "📊 Eval Dashboard"])


# ============================================================
# CHAT TAB
# ============================================================
with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Sidebar controls
    with st.sidebar:
        st.header("Retrieval settings")
        k = st.slider("Top-K chunks", 1, 10, config.TOP_K)
        if st.button("Clear chat"):
            st.session_state.messages = []
            st.rerun()
        st.markdown("---")
        st.caption("Try:")
        for example in [
            "What was NVIDIA's data center revenue?",
            "How does Apple manage supply chain risk?",
            "What are Microsoft's main revenue segments?",
        ]:
            if st.button(example, use_container_width=True):
                st.session_state.pending = example
                st.rerun()

    # Render history
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if "chunks" in m:
                with st.expander(f"📚 Retrieved {len(m['chunks'])} chunks"):
                    for i, c in enumerate(m["chunks"]):
                        st.markdown(
                            f"**[#{i+1}]** `{c['source']}` · score `{c['score']:.3f}`"
                        )
                        st.text(c["text"][:600] + ("..." if len(c["text"]) > 600 else ""))
                        st.markdown("---")

    # Handle input (either typed or example button)
    prompt = st.chat_input("Ask a question about the filings...")
    if not prompt and st.session_state.get("pending"):
        prompt = st.session_state.pop("pending")

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching filings..."):
                result = rag.answer(prompt, k=k)
            st.markdown(result["answer"])
            with st.expander(f"📚 Retrieved {len(result['chunks'])} chunks"):
                for i, c in enumerate(result["chunks"]):
                    st.markdown(
                        f"**[#{i+1}]** `{c['source']}` · score `{c['score']:.3f}`"
                    )
                    st.text(c["text"][:600] + ("..." if len(c["text"]) > 600 else ""))
                    st.markdown("---")

        st.session_state.messages.append(
            {"role": "assistant", "content": result["answer"], "chunks": result["chunks"]}
        )


# ============================================================
# EVAL TAB
# ============================================================
with tab_eval:
    if not os.path.exists(config.EVAL_RESULTS):
        st.warning(
            "No eval results yet. Run **`python evaluate.py 30`** in your terminal "
            "to generate evals over 30 queries (~3 min), then refresh."
        )
        st.stop()

    with open(config.EVAL_RESULTS) as f:
        results = json.load(f)

    if not results:
        st.warning("Eval file exists but is empty. Re-run `python evaluate.py`.")
        st.stop()

    # Build dataframe
    df = pd.DataFrame(
        [
            {
                "idx": i,
                "question": r["question"],
                "answer": r["answer"],
                "ground_truth": r["ground_truth"],
                "faithfulness": r["faithfulness"]["score"],
                "answer_relevance": r["answer_relevance"]["score"],
                "context_relevance": r["context_relevance"]["score"],
                "gt_match": r["gt_match"]["score"]
                if r["gt_match"]["score"] is not None
                else None,
                "faith_reason": r["faithfulness"]["reasoning"],
                "relev_reason": r["answer_relevance"]["reasoning"],
                "ctx_reason": r["context_relevance"]["reasoning"],
                "gt_reason": r["gt_match"]["reasoning"],
                "top_source": r["chunks"][0]["source"] if r["chunks"] else "",
                "top_score": r["chunks"][0]["score"] if r["chunks"] else 0.0,
            }
            for i, r in enumerate(results)
        ]
    )

    # ---- Headline metrics ----
    st.subheader("Headline Metrics")
    metrics = ["faithfulness", "answer_relevance", "context_relevance", "gt_match"]
    labels = ["Faithfulness", "Answer Rel.", "Context Rel.", "GT Match"]
    cols = st.columns(4)
    for col, m, label in zip(cols, metrics, labels):
        val = df[m].mean()
        # Show a colored delta vs. a soft 0.8 target
        delta = val - 0.8
        col.metric(
            label,
            f"{val:.2f}" if pd.notna(val) else "—",
            delta=f"{delta:+.2f} vs 0.8 target",
            delta_color="normal" if delta >= 0 else "inverse",
        )

    st.caption(f"Across {len(df)} eval queries.")

    # ---- Distribution charts ----
    st.subheader("Score Distributions")
    melt = df.melt(
        value_vars=metrics, var_name="metric", value_name="score"
    ).dropna()
    fig = px.box(
        melt,
        x="metric",
        y="score",
        points="all",
        color="metric",
        height=380,
    )
    fig.update_layout(showlegend=False, yaxis_range=[-0.05, 1.05])
    st.plotly_chart(fig, use_container_width=True)

    # ---- Correlation: retrieval quality vs answer quality ----
    st.subheader("Does better retrieval → better answers?")
    fig2 = px.scatter(
        df,
        x="context_relevance",
        y="faithfulness",
        color="gt_match",
        hover_data=["question"],
        color_continuous_scale="RdYlGn",
        height=380,
        labels={
            "context_relevance": "Context relevance (retrieval)",
            "faithfulness": "Faithfulness (generation)",
            "gt_match": "GT match",
        },
    )
    st.plotly_chart(fig2, use_container_width=True)

    # ---- Failure analysis ----
    st.subheader("⚠️ Lowest-scoring queries (drill in)")
    df["min_score"] = df[["faithfulness", "answer_relevance", "context_relevance"]].min(
        axis=1
    )
    worst = df.nsmallest(min(10, len(df)), "min_score")

    for _, row in worst.iterrows():
        score_summary = (
            f"faith={row['faithfulness']:.2f} · rel={row['answer_relevance']:.2f} · "
            f"ctx={row['context_relevance']:.2f} · gt={row['gt_match']:.2f}"
            if pd.notna(row["gt_match"])
            else f"faith={row['faithfulness']:.2f} · rel={row['answer_relevance']:.2f} · "
            f"ctx={row['context_relevance']:.2f}"
        )
        with st.expander(f"❌ {row['question'][:90]}  ({score_summary})"):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Generated answer:**")
                st.info(row["answer"])
            with c2:
                st.markdown("**Ground truth:**")
                st.success(row["ground_truth"] or "—")
            st.markdown("**Judge reasoning:**")
            st.markdown(f"- 🎯 *Faithfulness ({row['faithfulness']:.2f}):* {row['faith_reason']}")
            st.markdown(f"- 💬 *Answer relevance ({row['answer_relevance']:.2f}):* {row['relev_reason']}")
            st.markdown(f"- 🔍 *Context relevance ({row['context_relevance']:.2f}):* {row['ctx_reason']}")
            if pd.notna(row["gt_match"]):
                st.markdown(f"- ✅ *GT match ({row['gt_match']:.2f}):* {row['gt_reason']}")

            # Retrieved chunks
            r = results[int(row["idx"])]
            st.markdown("**Retrieved chunks:**")
            for i, c in enumerate(r["chunks"]):
                st.markdown(
                    f"  - [#{i+1}] `{c['source']}` · score `{c['score']:.3f}` — "
                    f"{c['text'][:200]}..."
                )

    # ---- Full table ----
    with st.expander("📋 Full eval table"):
        show_cols = [
            "question",
            "faithfulness",
            "answer_relevance",
            "context_relevance",
            "gt_match",
            "top_source",
            "top_score",
        ]
        st.dataframe(df[show_cols], use_container_width=True, height=400)

    # ---- Recommendations ----
    st.subheader("🎯 Recommendations")
    recs = []
    avg_ctx = df["context_relevance"].mean()
    avg_faith = df["faithfulness"].mean()
    avg_gt = df["gt_match"].mean() if df["gt_match"].notna().any() else None

    if avg_ctx < 0.7:
        recs.append(
            "**Retrieval is the bottleneck** (context relevance < 0.7). Try: "
            "(a) larger embedding model (`bge-base-en-v1.5`), "
            "(b) add a reranker (e.g. Cohere or `bge-reranker-base`), "
            "(c) increase `TOP_K` to 8–10, "
            "(d) re-chunk if your docs have long passages."
        )
    if avg_faith < 0.85:
        recs.append(
            "**Faithfulness is leaking** (< 0.85). The generator is going beyond context. "
            "Tighten `SYSTEM_PROMPT` in `rag.py`, lower `num_predict`, or upgrade the generator "
            "to `llama3:70b` (set `GENERATOR_MODEL` in `.env`)."
        )
    if avg_gt is not None and avg_gt < avg_faith - 0.15:
        recs.append(
            "**Faithful but wrong** — the model is faithful to retrieved context, but the "
            "retrieved context doesn't contain the right answer. This is a retrieval problem "
            "masquerading as generation. Improve retrieval first."
        )
    if not recs:
        recs.append("✅ All metrics look healthy. Ship it.")

    for r in recs:
        st.markdown(f"- {r}")