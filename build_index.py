from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


DATA_DIR = Path("data")
VECTORSTORE_DIR = Path("vectorstore")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120


def load_guidelines():
    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in '{DATA_DIR}'. Add the WHO guideline PDFs first."
        )

    documents = []

    for pdf_path in pdf_files:
        print(f"Loading: {pdf_path.name}")
        pages = PyPDFLoader(str(pdf_path)).load()

        # Keep source paths and zero-based page metadata for later citations.
        for page in pages:
            page.metadata["source"] = str(pdf_path)

        documents.extend(pages)

    print(f"Loaded {len(documents)} pages from {len(pdf_files)} PDF files.")
    return documents


def build_index():
    documents = load_guidelines()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No text chunks were created. Check that the PDFs contain extractable text.")

    print(f"Created {len(chunks)} chunks.")

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(chunks, embeddings)

    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(VECTORSTORE_DIR))

    print(f"FAISS index saved to '{VECTORSTORE_DIR}'.")


if __name__ == "__main__":
    build_index()
