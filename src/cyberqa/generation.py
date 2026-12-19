"""Task 2: generation backend. Uses a seq2seq LLM (FLAN-T5) when available; otherwise a clearly labelled
deterministic extractive fallback that is NOT an LLM and must not be reported as one."""
import re

from . import config
from .retrieval import content_terms

ABSTAIN_TEXT = "I cannot establish this from the supplied evidence."
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


class Generator:
    def __init__(self, model_name: str = config.GEN_MODEL_NAME, allow_fallback: bool = True):
        self.model_name = model_name
        self.load_error = None
        self.model = self.tokenizer = None
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            self._torch = torch
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            self.model.eval()
            self.backend = model_name
        except Exception as e:  # noqa: BLE001
            if not allow_fallback:
                raise
            self.load_error = str(e)[:300]
            self.backend = "extractive fallback (NOT an LLM)"

    @property
    def is_llm(self) -> bool:
        return self.model is not None

    def __call__(self, prompt: str, question: str = "", evidence: list[dict] | None = None,
                 max_new_tokens: int = config.MAX_NEW_TOKENS) -> str:
        if self.is_llm:
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=config.MAX_INPUT_TOKENS)
            with self._torch.no_grad():
                out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1)
            return self.tokenizer.decode(out[0], skip_special_tokens=True).strip()
        return self.extract(question, evidence or [])

    @staticmethod
    def extract(question: str, evidence: list[dict], n_sentences: int = 2) -> str:
        """Pick the evidence sentences with the highest question-term overlap and cite their documents."""
        q = content_terms(question)
        if not q or not evidence:
            return ABSTAIN_TEXT
        scored = []
        for rank, r in enumerate(evidence):
            for sent in SENT_SPLIT.split(r["text"]):
                score = len(q & content_terms(sent)) / len(q)
                if score > 0:
                    scored.append((score, -rank, f'{sent.strip()} [{r["doc_id"]}]'))
        if not scored:
            return ABSTAIN_TEXT
        scored.sort(reverse=True)
        picked = list(dict.fromkeys(s for _, _, s in scored[:n_sentences]))
        return " ".join(picked)
