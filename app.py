
import os
import streamlit as st
from rag_engine import ask_guidelines

st.set_page_config(
    page_title="Medical Guidelines RAG Assistant",
    page_icon="🩺",
    layout="wide",
)

st.title("Medical Guidelines RAG Assistant")
st.caption("Grounded answers with source and page citations from WHO guidelines.")

with st.sidebar:
    st.header("Retrieval Settings")
    top_k = st.slider("Retrieved chunks (k)", min_value=2, max_value=8, value=4)
    show_chunks = st.checkbox("Show retrieved guideline chunks", value=False)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()
    st.markdown("---")
    st.markdown("**Guidelines Indexed:**")
    st.markdown("- `WHO-UCN-NCD-20.1-eng.pdf`")
    st.markdown("- `ist pdf.pdf`")
    st.markdown("- `9789241548397_eng.pdf`")

if "messages" not in st.session_state:
    st.session_state.messages = []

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
