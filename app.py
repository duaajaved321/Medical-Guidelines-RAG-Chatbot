import streamlit as st
from rag_engine import ask_guidelines

st.set_page_config(
    page_title="Medical Guidelines RAG Assistant",
    page_icon="🩺",
    layout="wide",
)

st.title("Medical Guidelines RAG Assistant")
st.caption("Grounded answers with source and page citations from WHO guidelines.")

TOPICS = [
    "Type 2 Diabetes (diagnosis, glucose control, insulin, foot & complications)",
    "Hypertension in Adults (BP thresholds, first-line & combination therapy, targets)",
    "Primary Care NCDs (asthma, COPD, cardiovascular & stroke risk, low-resource care)",
]

SAMPLE_QUESTIONS = [
    "What are the WHO diagnostic criteria for Type 2 diabetes?",
    "What is the blood pressure threshold for initiating pharmacological treatment for hypertension in adults?",
    "Which drug classes are recommended as first-line agents for hypertension?",
    "How should stable asthma and COPD be managed in primary health care in low-resource settings?",
    "How is severe hypoglycaemia or diabetic foot assessed and managed according to the diabetes guidelines?",
]

with st.sidebar:
    st.header("Retrieval Settings")
    top_k = st.slider("Retrieved chunks (k)", min_value=2, max_value=8, value=4)
    show_chunks = st.checkbox("Show retrieved guideline chunks", value=False)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.markdown("**Topics Included:**")
    for topic in TOPICS:
        st.markdown(f"- {topic}")

    st.markdown("---")
    st.markdown("**Indexed Guidelines:**")
    st.markdown("- `WHO-UCN-NCD-20.1-eng.pdf`")
    st.markdown("- `ist pdf.pdf`")
    st.markdown("- `9789241548397_eng.pdf`")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.expander("Topics Included & Sample Questions", expanded=len(st.session_state.messages) == 0):
    st.markdown("**Topics Covered:**")
    for topic in TOPICS:
        st.markdown(f"- {topic}")

    st.markdown("**Try a Sample Question:**")
    selected_sample = None
    cols = st.columns(2)
    for idx, q in enumerate(SAMPLE_QUESTIONS):
        with cols[idx % 2]:
            if st.button(q, key=f"sample_{idx}", use_container_width=True):
                selected_sample = q

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption("Sources: " + ", ".join(msg["sources"]))

typed_question = st.chat_input("Ask a medical guideline question...")
question_to_run = selected_sample or typed_question

if question_to_run:
    st.session_state.messages.append({"role": "user", "content": question_to_run})
    with st.chat_message("user"):
        st.markdown(question_to_run)

    with st.chat_message("assistant"):
        with st.spinner("Searching guidelines..."):
            try:
                res = ask_guidelines(question_to_run, k=top_k)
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
