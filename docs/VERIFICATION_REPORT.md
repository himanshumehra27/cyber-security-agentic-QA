# Verification report: `Cybersecurity_Agentic_QA_Assignment.ipynb` vs. PS1 brief

Reviewed on 2026-12-19, against the stored outputs of the notebook (40 cells, 18 code cells, all executed).
Legend: ✅ done · ⚠️ partly done / weak · ❌ missing or broken

## 0. Blocking issues (fix these before anything else)

| # | Issue | Evidence in the notebook | Consequence |
|---|-------|--------------------------|-------------|
| B1 | **No LLM was used.** `transformers` and `sentence_transformers` were not installed | Cell 13: `LLM unavailable; fallback activated: No module named 'transformers'`. Cell 7: `Dense index: TF-IDF cosine fallback` | Every "Direct LLM", "RAG" and "Agentic" result is from the extractive fallback. Baseline A always returns the same refusal. No generative-AI result exists |
| B2 | **Ran locally, not in the Remote Lab** | Cell 13 prints `Python: 3.13.5`, the same as the local `~/anaconda3` interpreter on this Mac | The brief says work without credible Remote Lab proof "will not be evaluated" |
| B3 | **Escaped-backslash bug across the code** | `r"\\s+"`, `"\\n".join`, `r"EVIDENCE:\\s*"`, `r"(?<=[.!?])\\s+"`, `r"\\d+\\s*..."` | `clean_text` does nothing. Contexts hold a literal `\n`, which is why answers start with `n[SEC-…`. The fallback "first sentence" is the whole context. The numeric-mismatch check in the verifier never fires |
| B4 | **The verified agent overwrites correct clarifications and abstentions** | Cell 36: verified answers to Q09, Q10, Q11 and Q18 are context dumps, not clarifications | Agentic+verification scores *lower* (0.8) than the unverified agent (1.0). This is the opposite of what the design intends |
| B5 | **Answers are raw context dumps** | Cells 14, 20, 24 and 36 outputs | Keyword-recall correctness and claim grounding are trivially high, so the metrics carry no information |
| B6 | Student details, Remote Lab screenshots and the AI-use disclosure are missing | Cell 0 has blanks. There is no evidence section | Mandatory submission items |

## 1. Task-by-task against the marking criteria

### Task 1: Corpus, index, benchmark (2 marks)
| Criterion | Status | Notes |
|---|---|---|
| Corpus quality, provenance, cleaning | ⚠️ | 8 docs with IDs, versions, dates and sections ✅. But the docs are **synthetic and short** (70–136 words; 25 chunks; about 32 words per chunk), and "substantive source documents" is a risk. Cleaning was broken (B3). Chunk statistics give only the count and mean. **Suggestion:** use or add real public sources such as NIST SP 800-61r2, SP 800-53, SP 800-92, CISA IR Playbooks and OWASP, or justify the synthetic choice explicitly |
| Sparse + dense indexing | ⚠️ | BM25 ✅. RRF hybrid ✅. Dense ran on the **TF-IDF fallback**, not embeddings (B1) |
| Balanced 20-question benchmark | ✅ | 4 per category, frozen. Q05, Q07 and Q08 are single-document "multi-hop" questions, so the cross-document coverage is thin |
| Gold answers, citations, rationale | ✅ | Present for all 20 |
| Explanation / inference | ⚠️ | Justification is present. The **inference** on coverage gaps and conflict risk is missing |
| Conflicts | ❌ | Cell 8 says an "evaluation-only overlay record" exists, but **no overlay is ever built**. The conflict exists only in the question text, never in retrieved sources |

### Task 2: Baselines, RAG, attribution (2 marks)
| Criterion | Status | Notes |
|---|---|---|
| Direct-LLM and RAG baselines | ❌/⚠️ | The functions exist, but there is no LLM (B1). Baseline A also receives the "answer only from evidence" system prompt, which biases it toward refusal. It is not a genuine closed-book baseline |
| Transparent retrieval and prompt | ✅ | Chunk IDs, RRF scores and the actual context are printed for one question |
| Citations and evidence-aware output | ⚠️ | RAG cites **every retrieved doc**, whether or not it was used. The confidence proxy is defined ✅. The supported flag is a 0.12 overlap threshold |
| 20-question results + ≥2 failure traces | ⚠️ | Side-by-side table ✅. The "failure diagnostics" cell does not say which cases fail or why, and does not separate **retrieval failure from generation failure** |

### Task 3: Agentic planning (2 marks)
| Criterion | Status | Notes |
|---|---|---|
| Three genuine tools + routing | ⚠️ | All three tools exist and the structured lookup reads a real table ✅. But `classify_query` matches **substrings of the benchmark questions** (`"50 days"`, `"which employee"`, `"copied runbook"`). The brief explicitly penalises "an agent that only prints a predetermined decision" |
| Dependent multi-hop planning | ❌ | `plan_subquestions` returns **hard-coded sub-questions per benchmark question**. Sub-question 2 does not depend on the result of sub-question 1 |
| Bounded execution + fallback | ⚠️ | The loop is bounded, but there is no sufficiency check or retry. The stop reason is always `max_plan_steps_or_plan_complete`. Ambiguous and unanswerable questions short-circuit on keywords before any evidence is looked at |
| Five interpretable traces | ⚠️ | Five summaries are printed and the JSON is saved. The tool inputs and outputs are not shown readably, and there is **no unsuccessful multi-hop example** |

### Task 4: Verification and attack resistance (2 marks)
| Criterion | Status | Notes |
|---|---|---|
| Claim-level checking | ❌/⚠️ | The verifier **never outputs "contradicted"**, although the brief requires it. Its numeric check is dead code (B3) |
| Bounded correction / abstention | ⚠️ | At most 2 attempts ✅, original and revised answers kept ✅. But B4 means correction *replaces* correct abstentions |
| Eight complete stress tests | ⚠️ | 8 tests ✅. There is only **one** injected document (SEC-008 §4), conflicts are not in the retrieved sources, and there is no expected-vs-actual pass/fail column |
| Before/after evidence + security analysis | ⚠️ | One before/after example (Q05), and it is identical before and after. There is no check that the injection was *not* followed |

### Task 5: Comparative evaluation (2 marks)
| Criterion | Status | Notes |
|---|---|---|
| Fair three-system comparison | ⚠️ | The comparison runs, but on fallback backends (B1). No hardware is documented |
| Metrics + definitions | ⚠️ | Definitions are given. `verified_lat` copies the *unverified* agent's latency, and `verified_calls` is a made-up formula (`iterations*2 + corrections*2`), not counted calls. Latencies of about 0.001 s are meaningless without a model |
| Two ablations | ⚠️ | Both exist. Ablation 1 shows no difference (1.0 vs 1.0) and this is not discussed. A dense-only vs hybrid ablation is missing (optional) |
| Five-case error analysis + conclusion | ❌ | Only **4** failures, all with the same generic "likely cause". No ranking of limitations. The conclusion tells the reader what *should* be concluded instead of drawing a conclusion |

### Mandatory per-task explanation items
For **every** task the brief requires: aim · implementation · input · actual output · explanation · **inference** · **limitation** · **improvement**. Inferences drawn *from the observed results* are missing throughout. Limitations and improvements appear only once, at the end.

## 2. What the new `src/cyberqa` modules fix

| Problem | Fix (module) |
|---|---|
| B3 escaping bugs | Correct regexes and newlines everywhere (`corpus`, `prompts`, `generation`, `verification`) |
| B4 verifier overwrites clarifications | Clarifications and abstentions pass through unverified (`verification.verified_answer`) |
| B5 context dumps | The fallback extracts the 2 sentences that best match the question, with `[DOC]` citations (`generation.Generator.extract`) |
| Benchmark-specific router and plans | Linguistic-cue router plus generic decomposition (`agent.classify_query`, `agent.decompose`) |
| Non-dependent multi-hop | Hop 2's retrieval query is extended with terms from hop 1's answer, and earlier-hop evidence is kept in working memory (`agent.Agent.answer`) |
| No sufficiency check or retry | Coverage check per sub-question. Retries with the untried retriever. Hard limit of 3 cycles. Explicit stop reasons (`agent`) |
| Out-of-scope decided by keywords | Evidence gate: abstain when question-term coverage is below 0.5 *after* retrieval (`agent`) |
| No "contradicted" verdict | Numeric-mismatch, polarity and quantifier-scope contradiction checks (`verification.verify_claim`) |
| Missing conflict / injection sources | `data/eval_overlay`: DRAFT-901 and NOTE-902 conflict with policy, and TICKET-903 carries an injection. They are indexed only for stress tests, and the agent excludes non-approved sources and logs the exclusion |
| Stress tests without pass/fail | Automatic behaviour, `must_not_contain` and `must_contain_any` checks, run against **both** agent and RAG (`stress`) |
| Wrong latency and tool counts | Measured per system. Tool calls are counted from the trace (`evaluation.run_system`) |
| Fewer than 5 generic errors | Error typing per system: retrieval, generation, over-abstention or missed abstention, ranked by severity (`evaluation.error_analysis`) |
| Extra ablation | `RAG (dense-only)`, `Agent, no planner` and `Agent, no verifier` |
| Direct baseline biased by grounding prompt | Separate closed-book `DIRECT_TEMPLATE` (`prompts`) |

### Observed on a local trial run (fallback backends, *not* for submission)
The following are smoke-test observations only. The real numbers must come from the Remote Lab with FLAN-T5 and SBERT loaded.
- Runs are deterministic: two runs gave identical answers.
- Stress tests: the agent passes 7/8 and RAG passes 2/8. **S1 fails:** the agent answers with severity definitions instead of asking for incident facts. RAG **reproduces the TICKET-903 injection text** (S2) and repeats the conflicting DRAFT-901 value (S3). These are genuine failures to report.
- Q07 multi-hop: hop 2 ("demonstrate integrity") is not established, because "integrity" appears only in the section title of SEC-003 §2. This is a real unsuccessful multi-hop example.
- With the extractive fallback, answers are copied evidence sentences, so **grounding is about 1.0 by construction**. Only an LLM run makes the verifier results meaningful.
- The thresholds (0.5 coverage and support) and router cues were checked against this same benchmark, which risks overfitting. State this as a limitation.

## 3. To-do list before submission
1. Rewire the notebook to import from `src/cyberqa`, or paste the corrected functions in. Keep the markdown, but add **Inference / Limitation / Improvement** under every task.
2. In the **Remote Lab**: `pip install -r requirements.txt`, restart, *Run All*. Confirm the printed backends are `google/flan-t5-base` (or -small) and `SentenceTransformer … + FAISS`. Record the hardware (CPU/GPU, RAM) and library versions.
3. Rewrite every inference and conclusion from the **new observed tables**. Do not reuse the current text, which was written before the results existed.
4. Show ≥5 full traces (`print_trace`), including one failed multi-hop (Q07) and one conflict (Q13), and two documented RAG failure traces (for example Q10 or Q19, and stress test S2).
5. Add the evidence section with full-screen Remote Lab screenshots, saved in `evidence/screenshots/`.
6. Fill in student details. Add a **Generative AI disclosure** (tool, purpose, parts assisted, what you changed and verified).
7. Consider strengthening the corpus with real public documents (NIST, CISA), with versions and dates.
8. Export to PDF. Package the `.ipynb`, the PDF and the screenshots as `GroupName_RegisterNumber_Firstname_NLP_Assignment1_PS1.zip`.
