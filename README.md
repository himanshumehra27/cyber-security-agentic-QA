# Cybersecurity Operations QA: RAG, Agentic Planning and Evidence Verification

NLP Applications, Assignment 1, Problem Statement 1 (Evidence-Grounded Agentic QA).

## Folder structure

```
cyber-security-agentic-QA/
├── Cybersecurity_Agentic_QA_Assignment.ipynb   # the notebook you submit: imports src/cyberqa, Run All in the Remote Lab
├── archive/first_run_executed_local.ipynb       # first executed run (local, before the fixes), development evidence
│                                                #   (the pre-refactor original is in ../archive/)
├── NLP_Applications_Assignment_1_PS1_Agentic_QA_SPK .docx   # problem statement
├── README.md
├── requirements.txt / pyproject.toml
├── data/
│   ├── corpus/            # Task 1: 8 approved source documents, one JSON each (id, version, date, sections)
│   ├── eval_overlay/      # Task 4: evaluation-only conflicting/injected docs (DRAFT-901, NOTE-902, TICKET-903)
│   ├── benchmark/         # Task 1: frozen 20-question benchmark + gold answers (benchmark.csv)
│   ├── structured/        # Task 3: policy lookup table for the structured-lookup tool
│   ├── stress_tests/      # Task 4: 8 stress tests with expected behaviour + automatic checks
│   └── review/            # Task 5: human_review.csv, the group's human verdicts on the 60 answers (never overwritten)
├── src/cyberqa/           # reusable modules (one per concern)
│   ├── config.py          # paths, seed, top-k, cycle/correction bounds, thresholds, model names
│   ├── corpus.py          # T1 load, clean, chunk, inventory, chunk statistics
│   ├── retrieval.py       # T1 BM25, SBERT+FAISS (TF-IDF fallback), RRF hybrid, dense/sparse-only modes
│   ├── benchmark.py       # T1 load + validate the frozen benchmark
│   ├── prompts.py         # T2 prompt templates, untrusted-evidence wrapping
│   ├── generation.py      # T2 FLAN-T5 generator (labelled extractive fallback)
│   ├── baselines.py       # T2 Baseline A (direct) and Baseline B (RAG), confidence definition
│   ├── tools.py           # T3 sparse / dense / structured-lookup tools + contracts table
│   ├── agent.py           # T3 router, dependent multi-hop planner, bounded loop, traces
│   ├── verification.py    # T4 claim splitting, supported/contradicted/not-established verifier, correction
│   ├── stress.py          # T4 stress-test runner with pass/fail checks (agent vs RAG)
│   ├── evaluation.py      # T5 metrics, comparison, category breakdown, ablations, error analysis
│   └── tracing.py         # readable trace printing + JSON export
├── scripts/run_pipeline.py   # end-to-end run of Tasks 1-5 (same modules as the notebook)
├── tests/test_pipeline.py    # smoke tests
├── outputs/{results,traces}/ # generated tables / JSON traces (written by the run)
├── evidence/screenshots/     # Remote Lab screenshots (put them here and embed them in the notebook)
├── docs/VERIFICATION_REPORT.md  # requirement-by-requirement review of the notebook
└── submission/               # stage the final ZIP + PDF here
```

## Run (in the Remote Lab)

```bash
pip install -r requirements.txt
python -m pytest -q tests            # smoke tests
python scripts/run_pipeline.py       # full run -> outputs/
```

In the notebook, put this in the first code cell and then import the modules:

```python
import sys; sys.path.insert(0, "src")
from cyberqa import config
from cyberqa.corpus import load_documents, chunk_documents, inventory, chunk_statistics
...
```

The run prints which generator and dense backend actually loaded. If it says `extractive fallback (NOT an LLM)`
or `TF-IDF cosine (FALLBACK ...)`, the results are **not** LLM results and must not be reported as such.

Submission naming: `GroupName_RegisterNumber_Firstname_NLP_Assignment1_PS1.zip` / `.pdf`.
