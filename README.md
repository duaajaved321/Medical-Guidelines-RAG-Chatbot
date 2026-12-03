# Medical Guidelines RAG Assistant

A modular Retrieval-Augmented Generation (RAG) chatbot that answers clinical questions strictly from official World Health Organization (WHO) medical guideline PDFs, complete with PDF and page-level citations, out-of-scope refusal handling, and an automated evaluation benchmark.

---

## Why I Built This Way

Medical Q&A tools fail when they guess or mix general internet knowledge with clinical guidelines. To keep the system reliable, transparent, and easy to maintain:

1. **Separated Offline Indexing from Online Querying:** PDFs are parsed, chunked, and embedded once into a persistent FAISS vector store (`vectorstore/`). At runtime, the app only reads the saved index—making queries fast and avoiding redundant compute.
2. **Strict Context Grounding & Citations:** The prompt restricts the LLM (`openai/gpt-oss-20b` via Groq) to the retrieved guideline chunks and requires PDF filename + page citations for every claim.
3. **Explicit Refusal on Out-of-Scope Questions:** When asked about topics not covered in the indexed guidelines, the assistant declines to answer instead of hallucinating.
4. **Measured Quality Instead of Guesswork:** Includes `evaluate.py` and `eval_results.csv` to track retrieval ranking (`Precision@4`, `MRR`) alongside LLM-judged Groundedness, Relevance, Citation Accuracy, and Refusal Accuracy.

---

## Indexed Knowledge Base (`data/`)

The vector store was built over **168 pages (573 chunks)** across three official WHO clinical guideline PDFs:
- `WHO-UCN-NCD-20.1-eng.pdf` — WHO *Diagnosis and Management of Type 2 Diabetes (HEARTS-D)*
- `ist pdf.pdf` — WHO *Guideline for the Pharmacological Treatment of Hypertension in Adults*
- `9789241548397_eng.pdf` — WHO *Prevention and Control of Noncommunicable Diseases: Guidelines for Primary Health Care in Low-Resource Settings*

---

## Project Structure

```text
Medical_RAG_Chatbot/
├── app.py               # Streamlit web app (Chat UI + Evaluation Benchmark tab)
├── rag_engine.py        # FAISS retrieval + Groq LLM generation with source/page citations
├── evaluate.py          # Automated benchmark script (Precision@4, MRR, Groundedness, Relevance, Refusal)
├── eval_results.csv     # Saved evaluation results across in-scope & out-of-scope test cases
├── requirements.txt     # Python dependencies for Streamlit Cloud / local deployment
├── vectorstore/         # Pre-built persistent FAISS index (index.faiss + index.pkl)
└── data/                # Source WHO medical guideline PDFs
```

---

## Tech Stack

- **Frontend:** Streamlit (`app.py`)
- **Orchestration & Retrieval:** LangChain, FAISS (`faiss-cpu`)
- **Embeddings:** Sentence-Transformers (`sentence-transformers/all-MiniLM-L6-v2`)
- **LLM Inference:** Groq API (`openai/gpt-oss-20b`, `temperature=0.1`)
- **Evaluation:** Python, Pandas, Deterministic Retrieval Metrics + LLM-as-a-Judge

---

## Evaluation Summary (`eval_results.csv`)

Evaluated across 6 clinical and out-of-scope test queries (`k = 4` retrieved chunks):

| Metric | Score | What It Measures |
| :--- | :---: | :--- |
| **Avg Precision@4** | **0.90** | Share of top-4 retrieved chunks matching the target WHO guideline & topic |
| **Avg MRR** | **1.00** | Top relevant guideline chunk consistently ranked at position #1 |
| **Avg Groundedness** | **4.83 / 5** | Answers remain strictly supported by retrieved guideline text |
| **Avg Answer Relevance** | **5.00 / 5** | Direct, focused answers (and accurate refusals on out-of-scope prompts) |
| **Citation Accuracy** | **67%** | Alignment between cited PDF pages and supporting chunks |
| **Avg End-to-End Latency** | **5.57 s** | Combined retrieval, answer generation, and judge evaluation time |

### Known Trade-offs & Error Analysis
- **Front-Matter vs. Body Chunks:** Broad diagnostic queries can occasionally retrieve early title/summary pages that share keywords with clinical tables; adjusting `k` or filtering front-matter pages improves coverage.
- **Multi-Part Query Citations:** Questions combining two clinical subtopics (e.g., severe hypoglycaemia *and* diabetic foot) can cause the model to merge points across chunks with partial page alignment.
- **Chunking Strategy:** Fixed-size recursive chunking (`800` characters, `120` overlap) is fast and simple, though section-aware chunking around clinical tables is a clear next improvement.

---

## How to Run & Deploy

### 1. Run Locally
```bash
pip install -r requirements.txt
export GROQ_API_KEY="your_groq_api_key"
streamlit run app.py
```

### 2. Deploy on Streamlit Community Cloud
1. Push `app.py`, `rag_engine.py`, `evaluate.py`, `eval_results.csv`, `requirements.txt`, and `vectorstore/` to a GitHub repository.
2. Connect the repository on [share.streamlit.io](https://share.streamlit.io) with **Main file path** set to `app.py`.
3. Add your API key in **App Settings -> Secrets**:
   ```toml
   GROQ_API_KEY = "your_groq_api_key"
   ```

---

## Disclaimer

This project is built for educational and portfolio demonstration purposes using public WHO clinical guidelines. It is not a substitute for professional medical advice, diagnosis, or treatment.
