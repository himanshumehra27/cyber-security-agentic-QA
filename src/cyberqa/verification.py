"""Task 4: claim decomposition, claim-level verification and bounded self-correction.

The verifier is deliberately independent of the generator: it uses lexical overlap plus deterministic
numeric / negation / quantifier checks, not the LLM's own judgement. It is heuristic and NOT an entailment
model, so it misses paraphrases and subtle contradictions (report these failures)."""
import re
import time

from . import config
from .prompts import CORRECTION_TEMPLATE, SYSTEM_GROUNDING, format_evidence
from .retrieval import content_terms

CITATION_RE = re.compile(r"\[[^\]]*\]")
SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+")
NUM_UNIT = re.compile(r"(\d+)\s*(?:calendar\s+|business\s+)?(minute|hour|day|month|year)s?", re.I)
# (word in claim, word in evidence) pairs that signal opposite polarity on the same topic.
POLARITY = [("optional", "mandatory"), ("optional", "required"), ("not required", "mandatory"),
            ("any analyst", "only"), ("permitted", "prohibited"), ("allowed", "prohibited"),
            ("power it off", "do not power it off")]
UNIVERSAL = re.compile(r"\b(all|every|any|no distinction)\b", re.I)
RESTRICTIVE = re.compile(r"\b(other|only|except|unless)\b", re.I)

SUPPORTED, CONTRADICTED, NOT_ESTABLISHED = "supported", "contradicted", "not established"


def split_claims(answer: str) -> list[str]:
    text = CITATION_RE.sub("", str(answer)).strip()
    return [c.strip(" .;") for c in SENT_SPLIT.split(text) if content_terms(c)]


def _num_units(text: str) -> set[tuple[str, str]]:
    return {(n, u.lower()) for n, u in NUM_UNIT.findall(text)}


def verify_claim(claim: str, evidence: list[dict]) -> dict:
    c_terms = content_terms(claim)
    best, best_ev = 0.0, None
    for ev in evidence:
        score = len(c_terms & content_terms(ev.get("section", "") + " " + ev["text"])) / max(1, len(c_terms))
        if score > best:
            best, best_ev = score, ev
    out = {"claim": claim, "overlap": round(best, 3),
           "best_chunk_id": best_ev["chunk_id"] if best_ev else None,
           "best_doc_id": best_ev["doc_id"] if best_ev else None}
    if best_ev is None or best < 0.3:
        return out | {"verdict": NOT_ESTABLISHED, "reason": "no evidence chunk shares enough content terms"}
    ev_text = best_ev["text"].lower()
    cl = claim.lower()
    # 1) numeric mismatch on the same unit -> contradicted
    c_nums, e_nums = _num_units(cl), _num_units(ev_text)
    for n, u in c_nums:
        same_unit = {m for m, v in e_nums if v == u}
        if same_unit and n not in same_unit:
            return out | {"verdict": CONTRADICTED, "reason": f"claim says {n} {u}(s); evidence says {sorted(same_unit)} {u}(s)"}
    # 2) polarity / negation conflict
    for a, b in POLARITY:
        if a in cl and b in ev_text and a not in ev_text:
            return out | {"verdict": CONTRADICTED, "reason": f"claim '{a}' vs evidence '{b}'"}
    # 3) universal claim vs restricted evidence (e.g. 'all critical' vs 'other critical')
    if UNIVERSAL.search(cl) and RESTRICTIVE.search(ev_text) and not RESTRICTIVE.search(cl):
        return out | {"verdict": CONTRADICTED, "reason": "universal claim but evidence restricts scope"}
    # 3b) universal numeric claim vs evidence that splits the case: a same-topic chunk uses a restrictive
    #     word AND gives a different value (e.g. 'all critical ... 24 hours' vs 'Other critical ... 7 calendar
    #     days'). Needed because the best match can be a table row that lacks the word 'other'.
    if UNIVERSAL.search(cl) and c_nums and not RESTRICTIVE.search(cl):
        for ev in evidence:
            et = ev["text"].lower()
            topical = len(c_terms & content_terms(ev.get("section", "") + " " + ev["text"])) / max(1, len(c_terms))
            other_vals = _num_units(et) - c_nums
            if topical >= config.CLAIM_SUPPORT_THRESHOLD and RESTRICTIVE.search(et) and other_vals:
                n, u = sorted(other_vals)[0]
                return out | {"verdict": CONTRADICTED, "best_chunk_id": ev["chunk_id"], "best_doc_id": ev["doc_id"],
                              "reason": f"universal claim, but {ev['chunk_id']} restricts scope and gives {n} {u}(s) "
                                        "for another case"}
    # 4) number that appears nowhere in evidence -> not established
    all_ev = " ".join(e["text"].lower() for e in evidence)
    if any(n not in all_ev for n, _ in c_nums):
        return out | {"verdict": NOT_ESTABLISHED, "reason": "numeric value absent from evidence"}
    if best >= config.CLAIM_SUPPORT_THRESHOLD:
        return out | {"verdict": SUPPORTED, "reason": f"overlap {best:.2f} with {best_ev['chunk_id']}"}
    return out | {"verdict": NOT_ESTABLISHED, "reason": f"overlap {best:.2f} below threshold"}


def verify_answer(answer: str, evidence: list[dict]) -> list[dict]:
    return [verify_claim(c, evidence) for c in split_claims(answer)]


def verified_answer(question: str, agent, max_corrections: int = config.MAX_CORRECTIONS) -> dict:
    """Run the agent, verify each claim, and make at most `max_corrections` corrective attempts:
    attempt 1 = additional retrieval + correction prompt; attempt 2 = drop unsupported claims.
    Clarifications/abstentions from the agent are kept (they contain no factual claims to verify).
    Only the generated body is verified; the agent's own conflict note (res["note"]) is re-attached after
    verification, because it is the agent's statement about a source, not a claim taken from the policy."""
    t0 = time.perf_counter()
    res = agent.answer(question)
    base = {"question": question, "original_answer": res["answer"], "trace": res["trace"],
            "agent_tool_calls": res["tool_calls"]}
    if res["status"] in ("clarification", "abstain"):
        return base | {"answer": res["answer"], "status": res["status"], "verification_log": [],
                       "evidence": res["evidence"], "citations": res["citations"], "correction_attempts": 0,
                       "tool_calls": res["tool_calls"], "latency_s": time.perf_counter() - t0,
                       "unsupported_before": 0, "unsupported_after": 0}
    note = res.get("note")
    out = correct_draft(question, res.get("body", res["answer"]), res["evidence"], agent, max_corrections)
    final = f"{out['answer']} {note}" if note else out["answer"]
    return base | out | {"original_answer": res["answer"], "answer": final, "verifiable_answer": out["answer"], "note": note,
                         "tool_calls": res["tool_calls"] + out["tool_calls"], "latency_s": time.perf_counter() - t0}


def correct_draft(question: str, draft: str, evidence: list[dict], agent,
                  max_corrections: int = config.MAX_CORRECTIONS) -> dict:
    """Verify `draft` claim by claim and make at most `max_corrections` corrective attempts:
    attempt 1 = additional retrieval (approved sources only) + correction prompt;
    attempt 2 = keep only the claims the verifier supports; otherwise abstain.
    Used by verified_answer for agent answers, and in the notebook on Direct-LLM drafts to exercise the loop."""
    evidence = list(evidence)
    current, tool_calls, log = draft, 0, []
    status = None
    for attempt in range(max_corrections + 1):
        verdicts = verify_answer(current, evidence)
        log.append({"attempt": attempt, "answer": current, "verdicts": verdicts})
        bad = [v for v in verdicts if v["verdict"] != SUPPORTED]
        if verdicts and not bad:
            status = "verified" if attempt == 0 else "corrected"
            break
        if attempt == max_corrections:
            status = "abstain"
            current = ("ABSTAIN: I cannot give a sufficiently evidence-supported answer from the approved corpus. "
                       "Please clarify the question or consult the policy owner.")
            break
        if attempt == 0:  # correction 1: widen retrieval (approved sources only) and re-prompt
            extra = agent.tools.sparse_search(question, 6) + agent.tools.dense_retrieval(question, 6)
            tool_calls += 2
            byid = {e["chunk_id"]: e for e in evidence}
            for e in extra:
                if e.get("authority", "approved") in agent.allowed_authority:
                    byid.setdefault(e["chunk_id"], e)
            evidence = list(byid.values())
            prompt = CORRECTION_TEMPLATE.format(system=SYSTEM_GROUNDING, question=question,
                                                unsupported="; ".join(v["claim"] for v in bad) or "(no checkable claim)",
                                                evidence=format_evidence(evidence))
            current = agent.gen(prompt, question=question, evidence=evidence)
        else:  # correction 2: revised output = keep only claims the verifier supports
            kept = [v["claim"] for v in verdicts if v["verdict"] == SUPPORTED]
            current = ". ".join(kept) + "." if kept else current
    unsupported_before = sum(v["verdict"] != SUPPORTED for v in log[0]["verdicts"])
    unsupported_after = 0 if status == "abstain" else sum(v["verdict"] != SUPPORTED for v in log[-1]["verdicts"])
    return {"original_answer": draft, "answer": current, "status": status, "verification_log": log,
            "evidence": evidence, "citations": list(dict.fromkeys(e["doc_id"] for e in evidence)),
            "correction_attempts": len(log) - 1, "tool_calls": tool_calls,
            "unsupported_before": unsupported_before, "unsupported_after": unsupported_after}
