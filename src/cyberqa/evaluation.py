"""Task 5: controlled comparison, metric definitions, ablations and error analysis."""
import statistics

import numpy as np
import pandas as pd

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
        claims = verify_answer(r["answer"], r.get("evidence", [])) if observed_behavior(r["answer"], r.get("status")) == "answer" else []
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
