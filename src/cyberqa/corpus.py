"""Task 1: corpus loading, cleaning, section-level chunking and provenance."""
import json
import re
from pathlib import Path

import pandas as pd

from . import config


def load_documents(directory: Path = config.CORPUS_DIR) -> list[dict]:
    """Load every *.json document in `directory` (sorted by file name)."""
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(directory).glob("*.json"))]


def clean_text(text: str) -> str:
    """Collapse whitespace; keep technical tokens (SHA-256, SEC-003, Severity 1) intact."""
    return re.sub(r"\s+", " ", text).strip()


def chunk_documents(docs: list[dict]) -> pd.DataFrame:
    """One chunk per section, each carrying full provenance back to document + section."""
    rows = []
    for d in docs:
        for section, body in d["sections"].items():
            rows.append({
                "chunk_id": f'{d["doc_id"]}::{section.split(".")[0].strip()}',
                "doc_id": d["doc_id"],
                "title": d["title"],
                "version": d["version"],
                "date": d["date"],
                "authority": d.get("authority", "approved"),
                "section": section,
                "text": clean_text(body),
            })
    return pd.DataFrame(rows)


def inventory(docs: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{
        "doc_id": d["doc_id"], "title": d["title"], "version": d["version"], "date": d["date"],
        "authority": d.get("authority", "approved"), "sections": len(d["sections"]),
        "words": sum(len(v.split()) for v in d["sections"].values()),
    } for d in docs])


def chunk_statistics(chunk_df: pd.DataFrame) -> pd.Series:
    words = chunk_df.text.str.split().str.len()
    return pd.Series({
        "documents": chunk_df.doc_id.nunique(), "chunks": len(chunk_df),
        "mean_words": round(words.mean(), 1), "median_words": float(words.median()),
        "min_words": int(words.min()), "max_words": int(words.max()), "total_words": int(words.sum()),
    })
