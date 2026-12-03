import os
import streamlit as st
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

VECTORSTORE_DIR = "vectorstore"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-20b"


def _get_groq_api_key() -> str:
    for k in ("GROQ_API_KEY", "Groq_API_Key"):
        try:
            if k in st.secrets:
                return st.secrets[k]
        except Exception:
            pass
    for k in ("GROQ_API_KEY", "Groq_API_Key"):
        if os.getenv(k):
            return os.getenv(k)
    raise ValueError("GROQ_API_KEY not found in Streamlit Secrets or environment variables.")


@st.cache_resource
def load_vectorstore():
    if not os.path.exists(VECTORSTORE_DIR):
        raise FileNotFoundError(f"'{VECTORSTORE_DIR}' folder not found.")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return FAISS.load_local(
        VECTORSTORE_DIR,
        embeddings,
        allow_dangerous_deserialization=True,
    )


def ask_guidelines(question: str, k: int = 4) -> dict:
    vectorstore = load_vectorstore()
    docs = vectorstore.similarity_search(question, k=k)
    if not docs:
        return {
            "answer": "I could not find relevant information in the provided medical guidelines.",
            "sources": [],
            "chunks": [],
        }

    context_blocks = []
    sources = []
    for i, doc in enumerate(docs, start=1):
        source_name = os.path.basename(doc.metadata.get("source", "Unknown PDF"))
        page = doc.metadata.get("page", "N/A")
        page_label = page + 1 if isinstance(page, int) else page
        citation = f"{source_name} (page {page_label})"
        sources.append(citation)
        context_blocks.append(f"[Chunk {i} | {citation}]\n{doc.page_content}")

    llm = ChatGroq(
        model=LLM_MODEL,
        temperature=0.1,
        groq_api_key=_get_groq_api_key(),
    )

    prompt = f"""You are a medical guidelines assistant.
Answer the question using ONLY the guideline context provided below.
If the context does not clearly contain the answer, state clearly that the provided guidelines do not cover it.
Do not guess or add outside medical advice, and cite the source file and page number for each claim.

Context:
{chr(10).join(context_blocks)}

Question:
{question}

Answer:"""

    response = llm.invoke(prompt)
    return {
        "answer": response.content.strip(),
        "sources": list(dict.fromkeys(sources)),
        "chunks": [doc.page_content for doc in docs],
    }
