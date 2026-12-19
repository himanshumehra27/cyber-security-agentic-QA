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
