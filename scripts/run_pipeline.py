"""End-to-end run of Tasks 1-5 from the command line (the notebook calls the same modules).

    python scripts/run_pipeline.py            # writes tables to outputs/results and traces to outputs/traces
"""
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from cyberqa import config  # noqa: E402
from cyberqa.agent import Agent  # noqa: E402
from cyberqa.baselines import direct_answer, rag_answer  # noqa: E402
from cyberqa.benchmark import load_benchmark  # noqa: E402
from cyberqa.corpus import chunk_documents, chunk_statistics, inventory, load_documents  # noqa: E402
from cyberqa.evaluation import category_breakdown, compare, error_analysis, run_system  # noqa: E402
from cyberqa.generation import Generator  # noqa: E402
from cyberqa.retrieval import HybridRetriever  # noqa: E402
from cyberqa.stress import build_overlay_retriever, run_stress_suite  # noqa: E402
from cyberqa.tools import ToolBox  # noqa: E402
from cyberqa.tracing import print_trace, save_json  # noqa: E402
from cyberqa.verification import verified_answer  # noqa: E402

pd.set_option("display.width", 200, "display.max_colwidth", 80)


def main():
    config.set_seed()
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Task 1
    docs = load_documents()
    chunks = chunk_documents(docs)
    print(inventory(docs), "\n", chunk_statistics(chunks), sep="")
    retriever = HybridRetriever(chunks)
    bench = load_benchmark()
    gen = Generator()
    print(f"\nPython {platform.python_version()} | generator: {gen.backend} | dense: {retriever.dense_backend}")

    # Tasks 2-3
    tools = ToolBox(retriever)
    agent = Agent(tools, gen)
    traces = {}
    for qid in ["Q01", "Q05", "Q06", "Q09", "Q13", "Q18"]:
        q = bench.set_index("question_id").loc[qid, "question"]
        res = agent.answer(q)
        traces[qid] = res["trace"]
        print(f"\n===== TRACE {qid} =====")
        print_trace(res["trace"])
    save_json(traces, "agent_traces.json")

    # Task 4
    stress_df, stress_logs = run_stress_suite(agent, gen, build_overlay_retriever())
    print("\n", stress_df[["test_id", "kind", "agent_status", "agent_pass", "rag_pass", "agent_problems"]], sep="")
    stress_df.to_csv(config.RESULTS_DIR / "stress_tests.csv", index=False)
    save_json(stress_logs, "stress_test_logs.json")

    # Task 5
    systems = {
        "Direct LLM": lambda q: direct_answer(q, gen),
        "RAG (hybrid)": lambda q: rag_answer(q, retriever, gen),
        "Agentic + verification": lambda q: verified_answer(q, agent),
        # ablations
        "Agent, no verifier": agent.answer,
        "Agent, no planner": Agent(tools, gen, use_planner=False).answer,
        "RAG (dense-only)": lambda q: rag_answer(q, retriever, gen, mode="dense"),
    }
    records = {name: run_system(name, fn, bench) for name, fn in systems.items()}
    metrics = compare(records)
    print("\n", metrics.round(3), sep="")
    print("\n", category_breakdown(records).round(2), sep="")
    errors = error_analysis({k: records[k] for k in ["Direct LLM", "RAG (hybrid)", "Agentic + verification"]})
    print("\n", errors[["system", "question_id", "category", "error_type"]], sep="")
    metrics.to_csv(config.RESULTS_DIR / "metrics.csv", index=False)
    errors.to_csv(config.RESULTS_DIR / "error_analysis.csv", index=False)
    pd.concat(pd.DataFrame(r) for r in records.values()).to_csv(config.RESULTS_DIR / "per_question.csv", index=False)


if __name__ == "__main__":
    main()
