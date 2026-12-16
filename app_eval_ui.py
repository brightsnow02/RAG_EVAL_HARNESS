from pathlib import Path
import json
import streamlit as st

st.set_page_config(page_title="RAG Eval Harness Viewer", layout="wide")
st.title("RAG Evaluation Harness — Answers & Metrics")

# Point this to the output file your eval script writes (or load directly from your eval function)
default_results_path = Path("data/agent_eval_results.json")
results_file = st.text_input("Results JSON path", value=str(default_results_path))

if not Path(results_file).exists():
    st.info(
        "Save your run output (questions, answers, retrieval traces, and Ragas summary scores) "
        "to a JSON file from your eval script, then point this path to it."
    )
    st.stop()

data = json.loads(Path(results_file).read_text(encoding="utf-8"))
summary = data.get("summary_metrics", {})
items = data.get("results", [])

# 1. Top-level Ragas metrics
c1, c2, c3, c4 = st.columns(4)
c1.metric("Faithfulness", f"{summary.get('faithfulness', 0):.3f}")
c2.metric("Answer Relevancy", f"{summary.get('answer_relevancy', 0):.3f}")
c3.metric("Context Precision", f"{summary.get('context_precision', 0):.3f}")
c4.metric("Context Recall", f"{summary.get('context_recall', 0):.3f}")

st.divider()

# 2. Questions, answers, and retrieval traces
for idx, row in enumerate(items, start=1):
    st.subheader(f"[{idx}/{len(items)}] {row.get('question', '')}")
    st.markdown("**Answer:**")
    st.write(row.get("answer", ""))

    with st.expander("Retrieval Traces & Per-Item Scores"):
        st.json(row.get("scores", {}))
        for t_idx, ctx in enumerate(row.get("contexts", []), start=1):
            st.markdown(f"**Context {t_idx}:**")
            st.code(ctx, language="text")