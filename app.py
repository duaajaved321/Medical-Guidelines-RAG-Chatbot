import os
import pandas as pd
import streamlit as st
from rag_engine import ask_guidelines

st.set_page_config(page_title="Medical Guidelines RAG Assistant", page_icon="🩺", layout="wide")
st.title("Medical Guidelines RAG Assistant")
st.caption("Grounded answers with source and page citations from WHO guidelines.")

with st.sidebar:
    st.header("Retrieval Settings")
    top_k = st.slider("Retrieved chunks (k)", min_value=2, max_value=8, value=4)
    show_chunks = st.checkbox("Show retrieved guideline chunks", value=False)
    st.markdown("---")
    st.markdown("**Guidelines Indexed:**")
    st.markdown("- `WHO-UCN-NCD-20.1-eng.pdf`")
    st.markdown("- `ist pdf.pdf`")
    st.markdown("- `9789241548397_eng.pdf`")

if "messages" not in st.session_state:
    st.session_state.messages = []

tab_chat, tab_eval = st.tabs(["Ask Guidelines", "Evaluation Benchmark"])

with tab_chat:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                st.caption("Sources: " + ", ".join(msg["sources"]))

    user_q = st.chat_input("Ask a medical guideline question...")
    if user_q:
        st.session_state.messages.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        with st.chat_message("assistant"):
            with st.spinner("Searching guidelines..."):
                try:
                    res = ask_guidelines(user_q, k=top_k)
                    st.markdown(res["answer"])
                    if res["sources"]:
                        st.caption("Sources: " + ", ".join(res["sources"]))
                    if show_chunks and res["chunks"]:
                        with st.expander("Retrieved Chunks"):
                            for idx, ch in enumerate(res["chunks"], start=1):
                                st.markdown(f"**Chunk {idx}**")
                                st.write(ch)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": res["answer"],
                        "sources": res["sources"],
                    })
                except Exception as exc:
                    st.error(f"Error: {exc}")

with tab_eval:
    st.subheader("Evaluation Results (`eval_results.csv`)")
    if os.path.exists("eval_results.csv"):
        df_eval = pd.read_csv("eval_results.csv")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Avg Precision@4", f"{df_eval['precision@4'].dropna().mean():.2f}")
        c2.metric("Avg MRR", f"{df_eval['mrr'].dropna().mean():.2f}")
        c3.metric("Avg Groundedness", f"{df_eval['groundedness'].dropna().mean():.2f}/5")
        c4.metric("Avg Relevance", f"{df_eval['relevance'].dropna().mean():.2f}/5")
        st.dataframe(df_eval, use_container_width=True)
    else:
        st.info("Place `eval_results.csv` in the project root to show benchmark metrics.")
