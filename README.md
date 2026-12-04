# Medical Guidelines RAG Assistant

A Retrieval-Augmented Generation (RAG) chatbot that answers questions using a curated set of official World Health Organization (WHO) clinical guideline PDFs. It retrieves relevant passages from a FAISS vector index and uses an LLM to generate answers with source-document and page references.

The assistant is designed to stay within the retrieved guideline context. When the available passages do not support an answer, it is instructed to say that the indexed guidelines do not cover the question.

**Live demo:** https://medical-guidelines-rag-chatbot.streamlit.app/

---

## Application Screenshots

### Chatbot Interface
![Medical RAG Chatbot Image 1](<ScreenShots/Medical RAG Chatbot Image1.png>)

### Chatbot Response
![Medical RAG Chatbot Image 2](<ScreenShots/Medical RAG Chatbot Image2.png>)

## Key Features

- **Guideline-based answers:** Retrieves relevant passages from three WHO clinical guideline documents.
- **Semantic search:** Uses Sentence Transformers embeddings with a FAISS vector index.
- **Source and page references:** Displays the source PDF and page number associated with retrieved passages.
- **Context-grounded responses:** Prompts the LLM to answer using only the retrieved guideline context.
- **Out-of-scope handling:** Instructs the assistant not to guess when the retrieved guidelines do not contain the answer.
- **Adjustable retrieval:** Choose how many chunks to retrieve (2–8) from the Streamlit sidebar.
- **Retrieval transparency:** Optionally inspect the retrieved text chunks.
- **Evaluation script:** Measures retrieval ranking and uses an LLM judge to assess answer quality, citation accuracy, and refusal behavior.

## How It Works

```mermaid
flowchart TD
    A[User asks a question] --> B[Streamlit chat interface]
    B --> C[Load saved FAISS index]
    C --> D[Semantic similarity search]
    D --> E[Retrieve top-k guideline chunks]
    E --> F[Add source and page metadata]
    F --> G[Build context-grounded prompt]
    G --> H[Groq LLM]
    H --> I[Answer with source references]
    I --> J[Display answer in Streamlit]
```

1. The user enters a question in the Streamlit chat interface.
2. The app searches the saved FAISS index for the most relevant guideline chunks.
3. The retrieved chunks are combined with their PDF names and page numbers.
4. The prompt asks the LLM to answer only from this retrieved context and to cite its sources.
5. The app displays the answer and its source references. Retrieved chunks can also be viewed in the sidebar settings.

## Indexed Knowledge Base

The index is built from three WHO guideline PDFs. The current knowledge base is documented as **168 pages and 573 text chunks**.

| Source document | Main coverage |
|---|---|
| `WHO-UCN-NCD-20.1-eng.pdf` | Diagnosis and management of Type 2 diabetes |
| `ist pdf.pdf` | Pharmacological treatment of hypertension in adults |
| `9789241548397_eng.pdf` | Prevention and control of noncommunicable diseases in low-resource primary care settings |

Topics include diabetes diagnosis and management, hypertension treatment, asthma and COPD, and cardiovascular and stroke risk in primary care.

## Technology Stack

| Component | Technology |
|---|---|
| User interface | Streamlit |
| RAG framework | LangChain |
| Vector search | FAISS (`faiss-cpu`) |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| LLM provider | Groq |
| LLM model | `openai/gpt-oss-20b` |
| Evaluation | Python, Pandas, and LLM-as-a-judge |

## Evaluation

### Previously recorded benchmark results

The following results were recorded in an earlier evaluation run across **6 test questions** (5 in-scope and 1 out-of-scope), with **k = 4** retrieved chunks. They are included here so visitors can review the project's measured results without running the code.

| Metric | Recorded result | What it measures |
|---|---:|---|
| **Average Precision@4** | **0.90** | Share of the top-4 retrieved chunks matching the expected WHO guideline and topic |
| **Average MRR** | **1.00** | Ranking of the first relevant guideline chunk |
| **Average Groundedness** | **4.83 / 5** | How well generated answers were supported by retrieved guideline text |
| **Average Answer Relevance** | **5.00 / 5** | How directly the responses addressed the questions |
| **Citation Accuracy** | **67%** | Alignment between cited PDF pages and supporting retrieved chunks |
| **Average End-to-End Latency** | **5.57 s** | Recorded time for retrieval, answer generation, and judge evaluation |

These are historical benchmark results, not a newly executed evaluation. The benchmark is small and intended for development feedback; it does not establish clinical accuracy or validate the chatbot for medical use.

### Evaluation methodology

The evaluation script uses six test questions: five questions covered by the indexed guidelines and one out-of-scope question. It records:

- **Precision@4 and MRR** to assess retrieval ranking.
- **Groundedness and answer relevance** to assess generated responses.
- **Citation accuracy** to check whether citations match the supporting context.
- **Refusal accuracy** to assess handling of out-of-scope questions.
- **End-to-end latency** to record processing time.

Retrieval metrics use expected source and keyword checks. Response-quality scores are produced by an LLM judge. The script writes its results to `eval_results.csv`; this file is generated when the evaluation is run.

This is a small development benchmark, not a clinical validation study.

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/duaajaved321/Medical-Guidelines-RAG-Chatbot.git
cd Medical-Guidelines-RAG-Chatbot
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set your Groq API key

**Windows (PowerShell):**

```powershell
$env:GROQ_API_KEY="your_groq_api_key"
```

**macOS / Linux:**

```bash
export GROQ_API_KEY="your_groq_api_key"
```

For Streamlit Cloud, add `GROQ_API_KEY` to the app's Secrets settings. Never commit API keys to the repository.

### 5. Build the FAISS index (when needed)

Make sure the three WHO PDF files are placed in the `data/` directory, then run:

```bash
python build_index.py
```

This script loads the PDFs, splits their text into overlapping chunks (800 characters with 120 characters of overlap), creates embeddings, and saves the FAISS index in `vectorstore/`. Page metadata is preserved so retrieved passages can be linked back to their source pages.

You only need to rebuild the index when you add or replace source PDFs or change the chunking or embedding settings.

### 6. Start the app

```bash
streamlit run app.py
```

The app loads the saved FAISS index from the `vectorstore/` directory. The index is reused for queries rather than rebuilt each time the app runs.

## Project Structure

```text
Medical-Guidelines-RAG-Chatbot/
├── app.py              # Streamlit chat interface
├── rag_engine.py       # FAISS retrieval and Groq response generation
├── build_index.py      # Build the FAISS index from source PDFs
├── evaluate.py         # Retrieval and response evaluation
├── requirements.txt    # Project dependencies
├── vectorstore/        # Saved FAISS index and metadata
└── data/               # Source WHO guideline PDFs
```

## Design Decisions

- **Separate retrieval from the interface:** RAG logic lives in `rag_engine.py`, keeping the Streamlit app focused on user interaction.
- **Reuse the saved index:** The FAISS index is loaded and cached, avoiding repeated index loading during a session.
- **Preserve source metadata:** PDF names and page numbers are carried into the prompt so answers can be checked against the original guidelines.
- **Make uncertainty explicit:** The prompt tells the model to acknowledge when the retrieved context does not contain an answer.
- **Evaluate more than retrieval:** The benchmark includes checks for answer grounding, relevance, citations, and out-of-scope refusals.

## Limitations

- The chatbot can only answer from the three indexed guideline documents; it does not cover all medical conditions or the latest clinical updates.
- The evaluation set is small and is intended for development feedback, not proof of medical accuracy.
- Fixed-size chunking can miss context that spans multiple sections or pages.
- Citation quality depends on the relevance and completeness of the retrieved passages.

## Disclaimer

This project is for educational and portfolio demonstration purposes only. It is not a medical device and must not be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional for medical decisions.
