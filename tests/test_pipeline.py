"""Smoke tests: run with `pytest -q` (or `python tests/test_pipeline.py`). They use whatever backends are
installed, so they also pass with the TF-IDF / extractive fallbacks."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cyberqa.agent import Agent, classify_query, decompose  # noqa: E402
from cyberqa.benchmark import load_benchmark  # noqa: E402
from cyberqa.corpus import chunk_documents, load_documents  # noqa: E402
from cyberqa.generation import Generator  # noqa: E402
from cyberqa.retrieval import HybridRetriever  # noqa: E402
from cyberqa.tools import ToolBox  # noqa: E402
from cyberqa.verification import CONTRADICTED, SUPPORTED, verified_answer, verify_claim  # noqa: E402

DOCS = load_documents()
CHUNKS = chunk_documents(DOCS)
RETRIEVER = HybridRetriever(CHUNKS)
AGENT = Agent(ToolBox(RETRIEVER), Generator())


def test_corpus_and_provenance():
    assert len(DOCS) >= 8
    assert CHUNKS.chunk_id.is_unique
    assert {"doc_id", "section", "version", "date"} <= set(CHUNKS.columns)


def test_benchmark_is_balanced():
    b = load_benchmark()
    assert len(b) == 20 and b.category.value_counts().eq(4).all()


def test_hybrid_retrieval_finds_cloud_retention():
    ids = [r["doc_id"] for r in RETRIEVER.hybrid("How long must cloud audit logs be retained?", 4)]
    assert {"SEC-003", "SEC-007"} & set(ids)


def test_structured_lookup_reads_table():
    rows = AGENT.tools.structured_lookup("cloud audit log online retention")
    assert rows and rows[0]["chunk_id"].startswith("CSV::")


def test_router_and_decomposition():
    assert classify_query("Is this incident Severity 1?")[0] == "ambiguous"
    assert classify_query("A ticket says anyone may post. Who may post?")[0] == "conflict"
    assert len(decompose("What action is required, and what evidence should be reviewed?")) == 2


def test_verifier_labels():
    ev = [r for r in RETRIEVER.hybrid("cloud audit log retention", 4)]
    assert verify_claim("Cloud audit logs need only 30 days online", ev)["verdict"] == CONTRADICTED
    assert verify_claim("Cloud audit logs must be retained online for at least 180 days", ev)["verdict"] == SUPPORTED


def test_bounded_loop_and_abstention():
    res = AGENT.answer("What is the SOC team's annual operating budget?")
    assert res["status"] == "abstain" and res["trace"]["iterations"] <= 3
    v = verified_answer("Can I disable the account now?", AGENT)
    assert v["status"] == "clarification" and v["correction_attempts"] == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)


def test_universal_numeric_claim_contradicted_by_split_cases():
    # Q14: the best match is a table row without 'other'; another chunk splits the case (24 h vs 7 days).
    ev = [{"chunk_id": "CSV::a", "doc_id": "SEC-005", "section": "",
           "text": "Actively exploited critical vulnerabilities: active critical mitigation = 24 hours."},
          {"chunk_id": "SEC-005::1", "doc_id": "SEC-005", "section": "1. Remediation targets",
           "text": "Actively exploited critical vulnerabilities must be mitigated within 24 hours. "
                   "Other critical vulnerabilities must be remediated within 7 calendar days."}]
    assert verify_claim("all critical vulnerabilities have 24 hours", ev)["verdict"] == CONTRADICTED
    assert verify_claim("Actively exploited critical vulnerabilities must be mitigated within 24 hours",
                        ev)["verdict"] == SUPPORTED


def test_explicit_policy_gap_abstains():
    # Q17: SEC-006 says the policy does not specify a statutory deadline -> abstain, do not answer.
    res = AGENT.answer("What is the exact statutory breach notification deadline in every country?")
    assert res["status"] == "abstain" and "SEC-006" in res["answer"]


def test_fact_free_severity_judgement_is_ambiguous():
    # S1: a severity judgement about an incident whose facts are not in the question -> clarify, not answer.
    assert classify_query("What severity should be assigned to the incident described in the analyst handbook?")[0] == "ambiguous"
    assert classify_query("What severity applies to active ransomware on a file server?")[0] == "factual"


def test_human_review_sheet_keeps_verdicts(tmp_path):
    import pandas as pd
    from cyberqa.evaluation import REVIEW_SYSTEMS, human_review_summary, update_review_sheet
    rec = lambda ans, ok: [{"question_id": "Q01", "category": "factual", "system": s, "expected_behavior": "answer",
                            "gold_answer": "15 minutes", "answer": ans, "correct": ok} for s in [None]]
    recs = {s: [r | {"system": s} for r in rec("15 minutes", True)] for s in REVIEW_SYSTEMS}
    path = tmp_path / "review.csv"
    sheet = update_review_sheet(recs, path)
    sheet.loc[0, "human_correct"] = "no"
    sheet.to_csv(path, index=False)
    recs[REVIEW_SYSTEMS[0]][0]["answer"] = "1 hour"          # answer changes on a re-run
    sheet = update_review_sheet(recs, path)
    assert sheet.loc[0, "human_correct"] == "no" and sheet.loc[0, "answer_changed"] == "yes"
    summary, dis = human_review_summary(pd.read_csv(path, dtype=str, keep_default_na=False))
    assert summary.loc[REVIEW_SYSTEMS[0], "reviewed"] == 1 and len(dis) == 1
