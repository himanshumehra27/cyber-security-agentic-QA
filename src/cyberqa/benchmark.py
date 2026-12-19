"""Task 1: frozen 20-question benchmark (4 x factual, multi_hop, ambiguous, conflict, unanswerable)."""
import pandas as pd

from . import config

CATEGORIES = ["factual", "multi_hop", "ambiguous", "conflict", "unanswerable"]


def load_benchmark(path=config.BENCHMARK_PATH, validate: bool = True) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False)
    df["gold_doc_ids"] = df.gold_doc_ids.apply(lambda s: [x for x in str(s).split(";") if x])
    if validate:
        assert len(df) == 20, f"benchmark must have 20 questions, found {len(df)}"
        assert df.question_id.is_unique and df.question.is_unique, "duplicate question ids/texts"
        counts = df.category.value_counts().to_dict()
        assert all(counts.get(c) == 4 for c in CATEGORIES), f"need 4 per category, got {counts}"
    return df
