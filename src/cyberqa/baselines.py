"""Task 2: Baseline A (direct, closed-book) and Baseline B (RAG over the hybrid index)."""
import re
import time

from . import config
from .generation import Generator
from .prompts import DIRECT_TEMPLATE, RAG_TEMPLATE, SYSTEM_GROUNDING, format_evidence
from .retrieval import HybridRetriever, content_terms

DOC_ID_RE = re.compile(r"\b([A-Z]{2,8}-\d{3})\b")

CONFIDENCE_DEFINITION = (
    "evidence_coverage = |content terms of the question that occur in the supplied evidence| / "
    "|content terms of the question|. It is a retrieval-coverage proxy, NOT a calibrated probability "
    "of correctness. Direct answers have no evidence, so coverage is 0 by definition."
)


def evidence_coverage(question: str, records: list[dict]) -> float:
    q = content_terms(question)
    if not q:
        return 0.0
    e = set().union(*[content_terms(r.get("section", "") + " " + r["text"]) for r in records]) if records else set()
    return round(len(q & e) / len(q), 3)


def direct_answer(question: str, gen: Generator) -> dict:
    t0 = time.perf_counter()
    prompt = DIRECT_TEMPLATE.format(question=question)
    answer = gen(prompt, question=question, evidence=[])
    return {"system": "direct", "answer": answer, "citations": [], "supported": False, "confidence": 0.0,
            "retrieved_ids": [], "scores": [], "evidence": [], "prompt": prompt,
            "latency_s": time.perf_counter() - t0, "tool_calls": 0}


def rag_answer(question: str, retriever: HybridRetriever, gen: Generator, k: int = config.TOP_K,
               mode: str = "hybrid") -> dict:
    t0 = time.perf_counter()
    records = retriever.hybrid(question, k, mode=mode)
    prompt = RAG_TEMPLATE.format(system=SYSTEM_GROUNDING, question=question, evidence=format_evidence(records))
    answer = gen(prompt, question=question, evidence=records)
    retrieved_docs = list(dict.fromkeys(r["doc_id"] for r in records))
    cited = [d for d in dict.fromkeys(DOC_ID_RE.findall(answer)) if d in retrieved_docs]
    cov = evidence_coverage(question, records)
    return {"system": f"rag_{mode}", "answer": answer,
            "citations": cited or retrieved_docs[:1],
            "citation_source": "cited_in_answer" if cited else "top_retrieved_doc (model gave no valid citation)",
            "supported": cov >= config.SUFFICIENCY_THRESHOLD, "confidence": cov,
            "retrieved_ids": [r["chunk_id"] for r in records],
            "scores": [r.get("rrf") or r.get("cosine") or r.get("bm25") for r in records],
            "evidence": records, "prompt": prompt,
            "latency_s": time.perf_counter() - t0, "tool_calls": 1}
