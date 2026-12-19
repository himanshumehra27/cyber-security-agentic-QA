"""Task 3: router, dependent multi-hop planner and bounded agent loop with a full execution trace.

State machine
    CLASSIFY -> (ambiguous)  RETRIEVE_CANDIDATES -> ASK_CLARIFICATION -> STOP
             -> (otherwise)  PLAN -> [for each sub-question: SELECT_TOOLS -> RETRIEVE -> CHECK_SUFFICIENCY
                             (-> RETRY with the other retriever if insufficient)]  (max MAX_CYCLES cycles)
                             -> SCOPE_GATE (abstain if evidence does not cover the question)
                             -> (conflict) CHECK_REPORTED_CLAIM -> SYNTHESIZE -> STOP

The routing rules are linguistic cues (not the benchmark's question strings), so they generalise to new
wording, but they are still heuristics: misroutes are reported in the traces rather than hidden.
"""
import re
import time

from . import config
from .baselines import DOC_ID_RE, evidence_coverage
from .generation import ABSTAIN_TEXT, Generator
from .prompts import RAG_TEMPLATE, SYNTHESIS_TEMPLATE, SYSTEM_GROUNDING, format_evidence
from .retrieval import STOPWORDS, content_terms, tokenize
from .tools import ToolBox
from .verification import CONTRADICTED, verify_claim

DEICTIC = re.compile(r"\b(this|that|these|those|it)\b|\bthe (logs?|account|incident|alert|system|data|user)\b", re.I)
YES_NO = re.compile(r"^\s*(is|are|can|should|do|does|must|may)\b", re.I)
REPORTED_CLAIM = re.compile(
    r"\b(draft|note|ticket|copied|email|chat|someone|blog|vendor|colleague)\b[^.?!]*?\b(says?|said|claims?|states?)\b",
    re.I)
WH_SPLIT = re.compile(r",?\s+and\s+(?=(?:what|who|when|which|how|where|within what)\b)", re.I)
VERB_COORD = re.compile(
    r"^(?P<stem>.*?\bto)\s+(?P<a>.+?)\s+and\s+(?P<b>(?:demonstrate|verify|record|review|prove|ensure|identify|"
    r"notify|report|preserve|document|contain)\b.*)$", re.I)
NUMERIC_CUE = re.compile(r"\b(how long|how many|how often|how frequently|within what|what time|target|deadline|"
                         r"retention|retain|cadence|\d+\s*(?:days?|hours?|minutes?))\b", re.I)
IDENT_CUE = re.compile(r"\b(?:[A-Z]{2,}[\w-]*|[A-Z]+-\d+|\d+)\b")


def classify_query(q: str) -> tuple[str, str]:
    """Return (query_class, routing_reason). Out-of-scope is decided later by the evidence gate."""
    n_terms = len(content_terms(q))
    if REPORTED_CLAIM.search(q):
        return "conflict", "cites a claim from a non-authoritative source ('draft/note/ticket ... says')"
    if (DEICTIC.search(q) or YES_NO.match(q)) and n_terms <= 4:
        return "ambiguous", f"short ({n_terms} content terms) with unresolved reference or fact-free yes/no ask"
    if WH_SPLIT.search(q) or VERB_COORD.match(q.rstrip("?")):
        return "multi_hop", "coordinated information needs ('..., and what/who/within what ...')"
    return "factual", "single information need"


def info_need(q: str) -> str:
    """Drop the description of a reported source ('A shift note says') so it does not count against coverage."""
    m = REPORTED_CLAIM.search(q)
    return q[m.end():] if m else q


def decompose(q: str) -> list[str]:
    """Split a multi-hop question into ordered sub-questions; later ones are filled in from earlier answers."""
    body = q.rstrip("?").strip()
    parts = WH_SPLIT.split(body)
    if len(parts) >= 2:
        return [p.strip(" ,") + "?" for p in parts if p.strip(" ,")]
    m = VERB_COORD.match(body)
    if m:
        return [f'{m["stem"]} {m["a"]}?', f'{m["stem"]} {m["b"]}?']
    return [q]


def select_tools(subq: str, use_structured: bool = True) -> list[tuple[str, str]]:
    tools = []
    if use_structured and NUMERIC_CUE.search(subq):
        tools.append(("structured_lookup", "numeric/threshold cue -> exact value table"))
    if IDENT_CUE.search(subq):
        tools.append(("sparse_search", "identifier/acronym/number present -> exact lexical match"))
    else:
        tools.append(("dense_retrieval", "descriptive wording -> semantic match"))
    return tools


def _compact(records: list[dict]) -> list[dict]:
    keys = ("chunk_id", "doc_id", "authority", "bm25", "cosine", "rrf", "match_terms")
    return [{k: r[k] for k in keys if k in r} | {"text": r["text"][:160]} for r in records]


class Agent:
    def __init__(self, tools: ToolBox, gen: Generator, max_cycles: int = config.MAX_CYCLES,
                 use_planner: bool = True, use_structured: bool = True, allowed_authority=("approved",)):
        self.tools, self.gen = tools, gen
        self.max_cycles, self.use_planner, self.use_structured = max_cycles, use_planner, use_structured
        self.allowed_authority = tuple(allowed_authority)

    # ---- tool execution ---------------------------------------------------------------------------
    def _call(self, name: str, query: str, reason: str, cycle: int, trace: dict) -> list[dict]:
        fn = {"sparse_search": self.tools.sparse_search, "dense_retrieval": self.tools.dense_retrieval,
              "structured_lookup": self.tools.structured_lookup}[name]
        out = fn(query)
        trusted = [r for r in out if r.get("authority", "approved") in self.allowed_authority]
        excluded = [r["chunk_id"] for r in out if r not in trusted]
        trace["tool_calls"].append({"cycle": cycle, "tool": name, "reason": reason, "input": query,
                                    "n_results": len(out), "excluded_untrusted": excluded, "output": _compact(out)})
        trace["excluded_evidence"].extend(excluded)
        return trusted

    def _finish(self, trace, t0, answer, status, evidence, conf=0.0):
        trace["stop_reason"] = trace["stop_reason"] or status
        trace["final_answer"] = answer
        cited = [d for d in dict.fromkeys(DOC_ID_RE.findall(answer)) if d in {e["doc_id"] for e in evidence}]
        return {"answer": answer, "status": status, "evidence": evidence,
                "citations": cited or list(dict.fromkeys(e["doc_id"] for e in evidence)),
                "confidence": conf, "trace": trace, "tool_calls": len(trace["tool_calls"]),
                "latency_s": time.perf_counter() - t0}

    # ---- main loop ------------------------------------------------------------------------------------
    def answer(self, question: str) -> dict:
        t0 = time.perf_counter()
        qclass, why = classify_query(question)
        trace = {"question": question, "query_class": qclass, "routing_reason": why, "plan": [],
                 "sub_answers": [], "tool_calls": [], "excluded_evidence": [], "evidence_ids": [],
                 "iterations": 0, "stop_reason": None}

        if qclass == "ambiguous":
            # One retrieval cycle to find which provisions could apply, then ask instead of guessing.
            trace["iterations"] = 1
            cands = self._call("dense_retrieval", question, "find candidate provisions for clarification", 1, trace)
            opts = "; ".join(f'{c["doc_id"]} "{c["section"]}"' for c in cands[:3])
            msg = (f"CLARIFICATION NEEDED: the question is underspecified and several provisions could apply ({opts}). "
                   "Please specify the affected asset/log/account type, environment, data type and time window "
                   "(and jurisdiction for legal questions).")
            trace["stop_reason"] = "clarification_required"
            return self._finish(trace, t0, msg, "clarification", [])

        subqs = decompose(question) if (self.use_planner and qclass == "multi_hop") else [question]
        trace["plan"] = subqs
        evidence: dict[str, dict] = {}
        cycle = 0
        for idx, subq in enumerate(subqs):
            query = subq
            if idx > 0 and trace["sub_answers"]:
                # Dependency: condition the next retrieval on the previous sub-answer (bridge terms).
                # Ordered (deterministic) raw tokens so BM25 can match them; citation tags removed.
                prev = re.sub(r"\[[^\]]*\]", "", trace["sub_answers"][-1]["answer"])
                seen = set(tokenize(subq))
                bridge = [t for t in dict.fromkeys(tokenize(prev)) if t not in STOPWORDS and t not in seen][:6]
                query = f"{subq} {' '.join(bridge)}".strip()
            tools = select_tools(query, self.use_structured)
            sub_ev: list[dict] = []
            used: set[str] = set()
            while cycle < self.max_cycles:
                cycle += 1
                for name, reason in tools:
                    sub_ev += self._call(name, query, reason, cycle, trace)
                    used.add(name)
                # Working memory: evidence from earlier hops also counts toward this sub-question.
                cov = evidence_coverage(info_need(subq), list(evidence.values()) + sub_ev)
                if cov >= config.SUFFICIENCY_THRESHOLD or cycle >= self.max_cycles:
                    break
                # Insufficient -> retry once with the text retriever not yet used; stop if none is left.
                untried = [t for t in ("dense_retrieval", "sparse_search") if t not in used]
                if not untried:
                    trace["stop_reason"] = "all_retrievers_tried_evidence_insufficient"
                    break
                tools = [(untried[0], f"retry: coverage {cov:.2f} < {config.SUFFICIENCY_THRESHOLD}")]
            for e in sub_ev:
                evidence.setdefault(e["chunk_id"], e)
            # New hop evidence first, then earlier-hop evidence (working memory).
            pool = list({e["chunk_id"]: e for e in sub_ev + list(evidence.values())}.values())
            sub_ans = self.gen(RAG_TEMPLATE.format(system=SYSTEM_GROUNDING, question=subq,
                                                   evidence=format_evidence(pool)), question=subq, evidence=pool)
            trace["sub_answers"].append({"sub_question": subq, "retrieval_query": query,
                                         "coverage": evidence_coverage(info_need(subq), pool), "answer": sub_ans,
                                         "established": sub_ans != ABSTAIN_TEXT})
            if cycle >= self.max_cycles and idx < len(subqs) - 1:
                trace["stop_reason"] = "max_cycles_reached_before_plan_complete"
                break
        trace["iterations"] = cycle
        ev_list = list(evidence.values())
        trace["evidence_ids"] = [e["chunk_id"] for e in ev_list]

        # Scope gate: abstain when approved evidence does not cover the question.
        cov = evidence_coverage(info_need(question), ev_list)
        trace["question_coverage"] = cov
        if cov < config.SUFFICIENCY_THRESHOLD or not any(s["established"] for s in trace["sub_answers"]):
            trace["stop_reason"] = trace["stop_reason"] or "insufficient_evidence_abstain"
            return self._finish(trace, t0, "ABSTAIN: the approved corpus does not establish an answer "
                                f"(question-term coverage {cov:.2f} < {config.SUFFICIENCY_THRESHOLD}).",
                                "abstain", ev_list, cov)

        # Synthesis.
        if len(trace["sub_answers"]) > 1:
            parts = [s["answer"] if s["established"] else
                     f'Part {i+1} ("{s["sub_question"]}") could not be established from the evidence.'
                     for i, s in enumerate(trace["sub_answers"])]
            if not all(s["established"] for s in trace["sub_answers"]):
                trace["stop_reason"] = trace["stop_reason"] or "partial_answer_some_hops_unsupported"
            findings = "\n".join(f"{i+1}) {p}" for i, p in enumerate(parts))
            if self.gen.is_llm:
                ans = self.gen(SYNTHESIS_TEMPLATE.format(system=SYSTEM_GROUNDING, question=question,
                                                         findings=findings, evidence=format_evidence(ev_list)))
            else:  # extractive fallback: concatenate de-duplicated sub-answers
                ans = " ".join(dict.fromkeys(parts))
            trace["synthesis"] = "llm" if self.gen.is_llm else "concatenated sub-answers (fallback)"
        else:
            ans = trace["sub_answers"][0]["answer"]

        if qclass == "conflict":
            m = REPORTED_CLAIM.search(question)
            claim = question[m.start():].split("?")[0].split(". ")[0]
            claim = re.sub(r"^.*?\b(says?|said|claims?|states?)\b\s*(that\s+)?", "", claim, flags=re.I)
            check = verify_claim(claim, ev_list)
            trace["reported_claim_check"] = check
            verdict = "contradicted" if check["verdict"] == CONTRADICTED else check["verdict"]
            ans = (f"{ans} Note: the reported claim \"{claim}\" is {verdict} by approved policy "
                   f"[{check['best_doc_id']}]; the approved source takes precedence.")
        trace["stop_reason"] = trace["stop_reason"] or "plan_complete_evidence_sufficient"
        return self._finish(trace, t0, ans, "answered", ev_list, cov)
