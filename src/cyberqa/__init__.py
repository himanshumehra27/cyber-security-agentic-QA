"""cyberqa: evidence-grounded agentic QA over a cybersecurity-operations policy corpus.

Module map (one module per assignment concern):
    config        paths, seeds and experiment constants
    corpus        Task 1  - load, clean, chunk, inventory and chunk statistics
    retrieval     Task 1  - BM25 sparse index, dense index (SBERT+FAISS or TF-IDF fallback), RRF hybrid
    benchmark     Task 1  - frozen 20-question benchmark and gold references
    prompts       Task 2  - prompt templates and untrusted-evidence formatting
    generation    Task 2  - generator backend (FLAN-T5 or labelled extractive fallback)
    baselines     Task 2  - Baseline A (direct LLM) and Baseline B (RAG)
    tools         Task 3  - sparse / dense / structured-lookup tools with fixed contracts
    agent         Task 3  - router, dependent multi-hop planner and bounded agent loop
    verification  Task 4  - claim splitting, claim verifier, bounded self-correction
    stress        Task 4  - eight stress tests with automatic pass/fail checks
    evaluation    Task 5  - metrics, three-system comparison, ablations and error analysis
    tracing       shared  - readable trace printing and JSON export
"""
__version__ = "0.1.0"
