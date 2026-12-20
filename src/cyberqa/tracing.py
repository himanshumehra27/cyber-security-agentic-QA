"""Readable trace printing and JSON export for audit."""
import inspect
import json
from pathlib import Path

from . import config


def print_trace(trace: dict, max_text: int = 110) -> None:
    print(f"QUESTION   : {trace['question']}")
    print(f"CLASS      : {trace['query_class']}  ({trace['routing_reason']})")
    print(f"PLAN       : {trace['plan']}")
    for c in trace["tool_calls"]:
        print(f"  cycle {c['cycle']} | {c['tool']:<17} | {c['reason']}")
        print(f"      input : {c['input'][:max_text]}")
        for o in c["output"][:3]:
            score = {k: o[k] for k in ("bm25", "cosine", "rrf", "match_terms") if k in o}
            print(f"      -> {o['chunk_id']:<32} {score} {o['text'][:60]}...")
        if c["excluded_untrusted"]:
            print(f"      excluded (non-approved authority): {c['excluded_untrusted']}")
    for s in trace.get("sub_answers", []):
        print(f"  SUB-ANSWER [{s['coverage']:.2f}] {s['sub_question']} => {s['answer'][:max_text]}")
    if "reported_claim_check" in trace:
        r = trace["reported_claim_check"]
        print(f"  REPORTED CLAIM CHECK: '{r['claim']}' -> {r['verdict']} ({r['reason']})")
    print(f"EVIDENCE   : {trace.get('evidence_ids', [])}")
    print(f"ITERATIONS : {trace['iterations']}   STOP: {trace['stop_reason']}")
    print(f"ANSWER     : {trace.get('final_answer', '')[:400]}")


def save_json(obj, name: str, directory: Path = config.TRACE_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(json.dumps(obj, indent=2, default=str, ensure_ascii=False))
    return path


def show_source(*modules) -> None:
    """Print the full source of the given modules, so the executed notebook/PDF shows the implementation."""
    for m in modules:
        path = Path(inspect.getsourcefile(m))
        print(f"# {'=' * 20} {path.relative_to(config.ROOT)} {'=' * 20}")
        print(inspect.getsource(m))
