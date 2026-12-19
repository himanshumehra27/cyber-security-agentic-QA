"""Task 3: the three evidence tools and their contracts.

Every tool takes a query string and returns a list of evidence records:
    {chunk_id, doc_id, section, authority, text, <score>}
so the agent can treat their outputs uniformly and keep provenance."""
import pandas as pd

from . import config
from .retrieval import HybridRetriever, content_terms

TOOL_CONTRACTS = pd.DataFrame([
    {"tool": "sparse_search", "input": "query: str, k: int", "backend": "Okapi BM25 over section+text",
     "output": "top-k chunks with bm25 score (>0 only)", "use_when": "exact identifiers, acronyms, numbers"},
    {"tool": "dense_retrieval", "input": "query: str, k: int", "backend": "SBERT+FAISS (or TF-IDF fallback)",
     "output": "top-k chunks with cosine score", "use_when": "paraphrased / descriptive questions"},
    {"tool": "structured_lookup", "input": "query: str", "backend": "pandas filter over cyber_policy_lookup.csv",
     "output": "matching control rows (value + source doc/section)", "use_when": "numeric thresholds, deadlines, retention"},
])


class ToolBox:
    def __init__(self, retriever: HybridRetriever, policy_table: pd.DataFrame | None = None):
        self.retriever = retriever
        self.policy_table = policy_table if policy_table is not None else pd.read_csv(config.POLICY_TABLE_PATH)
        self._row_terms = [content_terms(f"{r.keywords} {r.applies_to} {r.control.replace('_', ' ')}")
                           for r in self.policy_table.itertuples()]

    def sparse_search(self, query: str, k: int = 3) -> list[dict]:
        return self.retriever.sparse(query, k)

    def dense_retrieval(self, query: str, k: int = 3) -> list[dict]:
        return self.retriever.dense_search(query, k)

    def structured_lookup(self, query: str, min_overlap: int = 2, max_rows: int = 4) -> list[dict]:
        """Genuine data access: scores every table row by term overlap with the query and returns the rows."""
        q = content_terms(query)
        scored = [(len(q & terms), i) for i, terms in enumerate(self._row_terms)]
        hits = sorted([x for x in scored if x[0] >= min_overlap], reverse=True)[:max_rows]
        out = []
        for score, i in hits:
            r = self.policy_table.iloc[i]
            out.append({"chunk_id": f"CSV::{r.control}", "doc_id": r.doc_id, "section": r.section,
                        "authority": "approved", "text": f"{r.applies_to}: {r.control.replace('_', ' ')} = {r.value}.",
                        "match_terms": int(score)})
        return out
