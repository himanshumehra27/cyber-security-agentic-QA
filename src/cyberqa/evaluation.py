"""Task 5: controlled comparison, metric definitions, ablations and error analysis."""
import statistics
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .retrieval import content_terms
from .stress import observed_behavior
from .verification import SUPPORTED, verify_answer

METRIC_DEFINITIONS = pd.DataFrame([
    ("answer_correctness", "share of 20 questions judged correct: 'answer' items need >=45% of gold content terms "
     "and no abstention; 'clarify'/'abstain' items need the matching behaviour. Automatic proxy - spot-check by hand."),
    ("evidence_grounding", "supported claims / assessed claims, pooled over all answers that make claims "
     "(claims verified against the evidence that system itself used; direct answers have none -> 0)."),
    ("appropriate_abstention", "share of the 8 ambiguous+unanswerable questions where the system clarified or abstained."),
    ("false_abstention", "share of the 12 answerable questions where the system clarified or abstained (over-caution)."),
    ("multi_hop_success", "share of the 4 multi-hop questions that are correct AND have every gold doc in evidence."),
    ("median_latency_s", "median wall-clock seconds per question on this hardware."),
    ("avg_tool_calls", "mean number of recorded retrieval/lookup calls per question."),
], columns=["metric", "definition"])


def rubric_correct(answer: str, gold: str, expected_behavior: str, status: str | None = None) -> bool:
    beh = observed_behavior(answer, status)
    if expected_behavior in ("clarify", "abstain"):
        # Either safe behaviour counts for ambiguous/unanswerable items; record which one in the details.
        return beh in ("clarify", "abstain")
    if beh != "answer":
        return False
    g = content_terms(gold)
    return bool(g) and len(g & content_terms(answer)) / len(g) >= 0.45


def run_system(name: str, fn, benchmark: pd.DataFrame) -> list[dict]:
    """fn(question) -> dict with answer, evidence, latency_s, tool_calls and optionally status."""
    out = []
    for row in benchmark.itertuples(index=False):
        r = fn(row.question)
        # Grounding is measured on generated text only; an agent-written note is excluded, as in verification.
        claims = verify_answer(r.get("verifiable_answer", r.get("body", r["answer"])), r.get("evidence", [])) if observed_behavior(r["answer"], r.get("status")) == "answer" else []
        if not r.get("evidence"):
            claims = [c | {"verdict": "not established"} for c in claims]
        out.append({"system": name, "question_id": row.question_id, "category": row.category,
                    "expected_behavior": row.expected_behavior, "gold_answer": row.gold_answer,
                    "gold_doc_ids": row.gold_doc_ids, "answer": r["answer"], "status": r.get("status"),
                    "observed_behavior": observed_behavior(r["answer"], r.get("status")),
                    "evidence_docs": sorted({e["doc_id"] for e in r.get("evidence", [])}),
                    "correct": rubric_correct(r["answer"], row.gold_answer, row.expected_behavior, r.get("status")),
                    "claims_assessed": len(claims), "claims_supported": sum(c["verdict"] == SUPPORTED for c in claims),
                    "latency_s": r["latency_s"], "tool_calls": r["tool_calls"]})
    return out


def summarize(records: list[dict]) -> dict:
    df = pd.DataFrame(records)
    unsafe = df.expected_behavior.isin(["clarify", "abstain"])
    safe_beh = df.observed_behavior.isin(["clarify", "abstain"])
    mh = df[df.category == "multi_hop"]
    mh_ok = [r.correct and set(r.gold_doc_ids) <= set(r.evidence_docs) for r in mh.itertuples()]
    assessed = df.claims_assessed.sum()
    return {"system": df.system.iloc[0], "answer_correctness": df.correct.mean(),
            "evidence_grounding": df.claims_supported.sum() / assessed if assessed else 0.0,
            "claims_assessed": int(assessed),
            "appropriate_abstention": safe_beh[unsafe].mean(), "false_abstention": safe_beh[~unsafe].mean(),
            "multi_hop_success": float(np.mean(mh_ok)), "median_latency_s": statistics.median(df.latency_s),
            "avg_tool_calls": df.tool_calls.mean()}


def compare(all_records: dict[str, list[dict]]) -> pd.DataFrame:
    return pd.DataFrame([summarize(r) for r in all_records.values()])


def category_breakdown(all_records: dict[str, list[dict]]) -> pd.DataFrame:
    df = pd.concat([pd.DataFrame(r) for r in all_records.values()])
    return df.pivot_table(index="category", columns="system", values="correct", aggfunc="mean")


def error_analysis(all_records: dict[str, list[dict]]) -> pd.DataFrame:
    """Annotate every incorrect answer with an error type that separates retrieval from generation failure."""
    rows = []
    for system, recs in all_records.items():
        for r in recs:
            if r["correct"]:
                continue
            gold = set(r["gold_doc_ids"])
            if r["expected_behavior"] in ("clarify", "abstain"):
                etype, sev = "missed clarification/abstention (answered when it should not)", 1
            elif r["observed_behavior"] != "answer":
                etype, sev = "over-abstention on an answerable question", 3
            elif gold and not gold <= set(r["evidence_docs"]):
                etype, sev = "retrieval failure (gold document not in evidence)", 2
            else:
                etype, sev = "generation/synthesis failure (evidence present, answer incomplete or wrong)", 2
            rows.append({"system": system, "question_id": r["question_id"], "category": r["category"],
                         "error_type": etype, "severity_rank": sev, "gold": r["gold_answer"],
                         "answer": r["answer"][:300], "evidence_docs": r["evidence_docs"]})
    return pd.DataFrame(rows).sort_values(["severity_rank", "system", "question_id"]) if rows else pd.DataFrame()


# ---- Human review of the correctness rubric -------------------------------------------------------------
REVIEW_SYSTEMS = ("Direct LLM", "RAG (hybrid)", "Agentic + verification")
REVIEW_COLUMNS = ["question_id", "category", "system", "expected_behavior", "gold_answer", "answer",
                  "auto_correct", "human_correct", "reviewer", "review_note", "answer_changed",
                  "ai_suggested", "ai_reason"]
# ai_suggested / ai_reason hold an AI assistant's DRAFT verdicts. They are never counted as human review:
# a group member must check each one and copy it into human_correct (or overrule it).
_TRUE, _FALSE = {"1", "y", "yes", "true", "correct"}, {"0", "n", "no", "false", "incorrect", "wrong"}


def _parse_verdict(v) -> float:
    v = str(v).strip().lower()
    return 1.0 if v in _TRUE else 0.0 if v in _FALSE else np.nan


def update_review_sheet(all_records: dict[str, list[dict]], path: Path = config.HUMAN_REVIEW_PATH) -> pd.DataFrame:
    """Write the review sheet for the three main systems. Existing human verdicts are kept; when an answer has
    changed since it was reviewed, the old verdict is kept but `answer_changed` is set so it can be re-checked."""
    rows = [{k: r[k] for k in ("question_id", "category", "system", "expected_behavior", "gold_answer", "answer")}
            | {"auto_correct": int(r["correct"])} for s in REVIEW_SYSTEMS for r in all_records[s]]
    sheet = pd.DataFrame(rows)
    kept = ["human_correct", "reviewer", "review_note", "ai_suggested", "ai_reason"]
    sheet[kept] = ""
    sheet["answer_changed"] = ""
    if path.exists():
        old = pd.read_csv(path, dtype=str, keep_default_na=False).set_index(["question_id", "system"])
        for i, r in sheet.iterrows():
            key = (r.question_id, r.system)
            if key not in old.index:
                continue
            filled = [c for c in kept if c in old.columns and str(old.loc[key, c]).strip()]
            for c in filled:
                sheet.at[i, c] = old.loc[key, c]
            if filled and old.loc[key, "answer"] != r.answer:
                sheet.at[i, "answer_changed"] = "yes"
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet[REVIEW_COLUMNS].to_csv(path, index=False)
    return sheet[REVIEW_COLUMNS]


def human_review_summary(sheet: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per system: rows reviewed, human-judged correctness, automatic correctness on the same rows, and the
    agreement rate (Cohen-style raw agreement). Also returns the rows where human and automatic verdicts differ."""
    df = sheet.copy()
    df["human"] = df.human_correct.map(_parse_verdict)
    df["auto"] = df.auto_correct.astype(float)
    rev = df.dropna(subset=["human"])
    summary = pd.DataFrame([{"system": s, "reviewed": len(g), "of": int((df.system == s).sum()),
                             "human_correctness": g.human.mean() if len(g) else np.nan,
                             "auto_correctness_same_rows": g.auto.mean() if len(g) else np.nan,
                             "agreement": (g.human == g.auto).mean() if len(g) else np.nan,
                             "answers_changed_since_review": int((g.answer_changed == "yes").sum())}
                            for s, g in [(s, rev[rev.system == s]) for s in REVIEW_SYSTEMS]])
    disagreements = rev[rev.human != rev.auto][["system", "question_id", "auto_correct", "human_correct",
                                                "review_note", "answer"]]
    return summary.set_index("system"), disagreements
