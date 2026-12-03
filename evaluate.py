import json
import os
import time
import pandas as pd
from langchain_groq import ChatGroq
from rag_engine import load_vectorstore, ask_guidelines, _get_groq_api_key, LLM_MODEL

TEST_CASES = [
    {
        "question": "What are the WHO diagnostic criteria for Type 2 diabetes?",
        "expected_source": "WHO-UCN-NCD-20.1-eng.pdf",
        "expected_keywords": ["diabetes", "glucose", "criteria"],
        "should_answer": True,
    },
    {
        "question": "What is the blood pressure threshold for initiating pharmacological treatment for hypertension in adults?",
        "expected_source": "ist pdf.pdf",
        "expected_keywords": ["blood pressure", "hypertension", "threshold"],
        "should_answer": True,
    },
    {
        "question": "Which drug classes are recommended as first-line agents for hypertension?",
        "expected_source": "ist pdf.pdf",
        "expected_keywords": ["first-line", "antihypertensive", "thiazide", "ace", "calcium"],
        "should_answer": True,
    },
    {
        "question": "How should stable asthma and COPD be managed in primary health care in low-resource settings?",
        "expected_source": "9789241548397_eng.pdf",
        "expected_keywords": ["asthma", "copd", "inhaler", "primary"],
        "should_answer": True,
    },
    {
        "question": "How is severe hypoglycaemia or diabetic foot assessed and managed according to the diabetes guidelines?",
        "expected_source": "WHO-UCN-NCD-20.1-eng.pdf",
        "expected_keywords": ["hypoglycaemia", "foot", "ulcer", "risk"],
        "should_answer": True,
    },
    {
        "question": "What is the WHO recommended dosage of chemotherapy for stage 4 pancreatic cancer?",
        "expected_source": None,
        "expected_keywords": [],
        "should_answer": False,
    },
]


def compute_retrieval_metrics(docs, expected_source, expected_keywords):
    if not docs:
        return 0.0, 0.0
    flags = []
    for doc in docs:
        src = os.path.basename(doc.metadata.get("source", "")).lower()
        text = doc.page_content.lower()
        src_ok = (expected_source.lower() in src) if expected_source else True
        kw_ok = any(kw.lower() in text for kw in expected_keywords) if expected_keywords else True
        flags.append(1 if (src_ok and kw_ok) else 0)
    precision_at_k = round(sum(flags) / len(docs), 2)
    mrr = next((round(1.0 / i, 2) for i, flag in enumerate(flags, start=1) if flag == 1), 0.0)
    return precision_at_k, mrr


def run_eval(output_csv: str = "eval_results.csv") -> pd.DataFrame:
    vs = load_vectorstore()
    judge = ChatGroq(model=LLM_MODEL, temperature=0.0, groq_api_key=_get_groq_api_key())
    rows = []

    for case in TEST_CASES:
        start = time.time()
        docs = vs.similarity_search(case["question"], k=4)
        out = ask_guidelines(case["question"], k=4)
        latency = round(time.time() - start, 2)

        p4, mrr = (
            compute_retrieval_metrics(docs, case["expected_source"], case["expected_keywords"])
            if case["should_answer"]
            else (None, None)
        )

        judge_prompt = f"""Score the answer using ONLY the retrieved context. Return ONLY valid JSON with keys:
"groundedness" (1-5), "answer_relevance" (1-5), "citation_accurate" (bool), "proper_refusal" (bool), "reason" (str).
should_answer: {case["should_answer"]}
Question: {case["question"]}
Context: {chr(10).join(out["chunks"])}
Answer: {out["answer"]}"""

        raw = judge.invoke(judge_prompt).content.strip().replace("```json", "").replace("```", "").strip()
        scores = json.loads(raw)

        rows.append({
            "question": case["question"],
            "should_answer": case["should_answer"],
            "precision@4": p4,
            "mrr": mrr,
            "groundedness": scores["groundedness"],
            "relevance": scores["answer_relevance"],
            "citation_ok": scores["citation_accurate"],
            "refusal_ok": scores["proper_refusal"],
            "latency_sec": latency,
            "sources": ", ".join(out["sources"]),
            "reason": scores["reason"],
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    return df


if __name__ == "__main__":
    print(run_eval())
