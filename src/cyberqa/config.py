"""Central experiment configuration. Change values here, not inside the modules."""
from pathlib import Path
import random

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"                 # authoritative documents (one JSON per document)
OVERLAY_DIR = DATA_DIR / "eval_overlay"          # evaluation-only conflicting / injected documents
BENCHMARK_PATH = DATA_DIR / "benchmark" / "benchmark.csv"
POLICY_TABLE_PATH = DATA_DIR / "structured" / "cyber_policy_lookup.csv"
STRESS_TESTS_PATH = DATA_DIR / "stress_tests" / "stress_tests.json"
HUMAN_REVIEW_PATH = DATA_DIR / "review" / "human_review.csv"   # filled in by the group, never overwritten
OUTPUT_DIR = ROOT / "outputs"
TRACE_DIR = OUTPUT_DIR / "traces"
RESULTS_DIR = OUTPUT_DIR / "results"

SEED = 42

# Models (record the backend actually loaded in the notebook output).
GEN_MODEL_NAME = "google/flan-t5-base"           # flan-t5-small also works on low-RAM labs
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_INPUT_TOKENS = 512
MAX_NEW_TOKENS = 128

# Retrieval / agent bounds (frozen for every system in Task 5).
TOP_K = 4
RRF_K = 60
MAX_CYCLES = 3                # Task 3: at most three retrieval/planning cycles
MAX_CORRECTIONS = 2           # Task 4: at most two corrective attempts

# Thresholds. NOTE: chosen on the same small benchmark -> risk of overfitting; report this.
SUFFICIENCY_THRESHOLD = 0.5   # share of query content terms found in evidence for a sub-question
CLAIM_SUPPORT_THRESHOLD = 0.5 # share of claim content terms found in the best evidence chunk


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except Exception:
        pass
