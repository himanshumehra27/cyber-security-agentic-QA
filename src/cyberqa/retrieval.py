"""Task 1: sparse (BM25), dense (Sentence-Transformers + FAISS, TF-IDF fallback) and hybrid (RRF) retrieval."""
import math
import re
from collections import Counter, defaultdict

import pandas as pd

from . import config

TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]*")
STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "by", "with", "is", "are", "be", "was",
    "what", "which", "who", "whom", "when", "where", "how", "why", "do", "does", "did", "must", "should",
    "can", "may", "if", "this", "that", "these", "those", "it", "its", "we", "i", "our", "you", "your",
    "s", "at", "as", "from", "has", "have", "been", "not", "no", "all", "any", "after", "than", "within",
    "required", "require", "requires", "policy", "approved", "say", "says", "said",
}


def tokenize(text: str) -> list[str]:
    return [t.lower().rstrip(".") for t in TOKEN_RE.findall(str(text))]


def stem(token: str) -> str:
    """Very light suffix stripping so 'credentials'~'credential', 'reviewed'~'review'."""
    if len(token) > 5 and token.endswith(("ies", "ied")):
        return token[:-3] + "y"
    for suf in ("ation", "ments", "ment", "ing", "ed", "es", "e", "s"):
        if len(token) > len(suf) + 3 and token.endswith(suf):
            return token[: -len(suf)]
    return token


def content_terms(text: str) -> set[str]:
    return {stem(t) for t in tokenize(text) if t not in STOPWORDS}


class BM25Index:
    """Okapi BM25 implemented from scratch (no external dependency)."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.tokens = [tokenize(x) for x in documents]
        self.tfs = [Counter(t) for t in self.tokens]
        self.k1, self.b = k1, b
        self.N = len(self.tokens)
        self.avgdl = sum(map(len, self.tokens)) / max(1, self.N)
        self.df = Counter(t for doc in self.tokens for t in set(doc))

    def search(self, query: str, k: int = 4) -> list[tuple[int, float]]:
        q = tokenize(query)
        scores = []
        for i, (doc, tf) in enumerate(zip(self.tokens, self.tfs)):
            score = 0.0
            for term in q:
                if term not in tf:
                    continue
                idf = math.log(1 + (self.N - self.df[term] + 0.5) / (self.df[term] + 0.5))
                denom = tf[term] + self.k1 * (1 - self.b + self.b * len(doc) / max(self.avgdl, 1))
                score += idf * tf[term] * (self.k1 + 1) / denom
            scores.append((i, score))
        return sorted(scores, key=lambda x: x[1], reverse=True)[:k]


_EMBEDDER_CACHE: dict = {}


class DenseIndex:
    """Sentence-Transformers + FAISS inner-product index; TF-IDF cosine if those are unavailable."""

    def __init__(self, texts: list[str], model_name: str = config.EMBED_MODEL_NAME, allow_fallback: bool = True):
        self.fallback_reason = None
        try:
            import faiss
            from sentence_transformers import SentenceTransformer
            if model_name not in _EMBEDDER_CACHE:
                _EMBEDDER_CACHE[model_name] = SentenceTransformer(model_name)
            self.embedder = _EMBEDDER_CACHE[model_name]
            vecs = self.embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False).astype("float32")
            self.index = faiss.IndexFlatIP(vecs.shape[1])
            self.index.add(vecs)
            self.backend = f"SentenceTransformer {model_name} + FAISS IndexFlatIP"
        except Exception as e:  # noqa: BLE001 - fallback is intentional and reported
            if not allow_fallback:
                raise
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.index = None
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
            self.vectors = self.vectorizer.fit_transform(texts)
            self.backend = "TF-IDF cosine (FALLBACK - not a neural embedding model)"
            self.fallback_reason = str(e)[:240]

    def search(self, query: str, k: int = 4) -> list[tuple[int, float]]:
        if self.index is not None:
            qv = self.embedder.encode([query], normalize_embeddings=True).astype("float32")
            scores, ids = self.index.search(qv, k)
            return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
        from sklearn.metrics.pairwise import cosine_similarity
        sims = cosine_similarity(self.vectorizer.transform([query]), self.vectors)[0]
        return sorted(((i, float(s)) for i, s in enumerate(sims)), key=lambda x: x[1], reverse=True)[:k]


class HybridRetriever:
    """Holds the chunk table plus both indexes; every result keeps chunk -> document -> section provenance."""

    def __init__(self, chunk_df: pd.DataFrame, embed_model_name: str = config.EMBED_MODEL_NAME,
                 allow_fallback: bool = True):
        self.chunk_df = chunk_df.reset_index(drop=True)
        texts = (self.chunk_df.section + " " + self.chunk_df.text).tolist()
        self.bm25 = BM25Index(texts)
        self.dense = DenseIndex(texts, embed_model_name, allow_fallback)

    @property
    def dense_backend(self) -> str:
        return self.dense.backend

    def _record(self, i: int, score: float, score_name: str) -> dict:
        row = self.chunk_df.iloc[i]
        return {"chunk_id": row.chunk_id, "doc_id": row.doc_id, "section": row.section, "version": row.version,
                "authority": row.authority, "text": row.text, score_name: round(float(score), 5)}

    def sparse(self, query: str, k: int = config.TOP_K) -> list[dict]:
        return [self._record(i, s, "bm25") for i, s in self.bm25.search(query, k) if s > 0]

    def dense_search(self, query: str, k: int = config.TOP_K) -> list[dict]:
        return [self._record(i, s, "cosine") for i, s in self.dense.search(query, k)]

    def hybrid(self, query: str, k: int = config.TOP_K, mode: str = "hybrid") -> list[dict]:
        """mode: 'hybrid' (BM25 + dense fused by reciprocal rank), 'dense' or 'sparse' (for ablations)."""
        if mode == "dense":
            return [r | {"rrf": None} for r in self.dense_search(query, k)]
        if mode == "sparse":
            return [r | {"rrf": None} for r in self.sparse(query, k)]
        pool = max(k, 6)
        fused = defaultdict(float)
        # RRF avoids mixing incomparable BM25 and cosine score scales.
        for rank, (i, s) in enumerate(self.bm25.search(query, pool), 1):
            if s > 0:
                fused[i] += 1 / (config.RRF_K + rank)
        for rank, (i, _) in enumerate(self.dense.search(query, pool), 1):
            fused[i] += 1 / (config.RRF_K + rank)
        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:k]
        return [self._record(i, s, "rrf") for i, s in ranked]
