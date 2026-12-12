"""Reorders the chunks a search returned. `load_reranker` picks the class for a model:
Qwen3-Reranker is a causal language model that is asked whether a passage answers a
question (the score is the probability of "yes"); other models are cross-encoders."""

from dataclasses import asdict

from chunking import embedding_text
from config import RERANKER_REPO

INSTRUCTION = "Given a question about a story, judge whether the passage helps answer it"
PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the "
    'Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
MAX_TOKENS = 1024


class Reranker:
    def __init__(self, repo: str = RERANKER_REPO, device: str | None = None) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(repo, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=dtype)
        self.model.to(self.device).eval()
        self._yes = self.tokenizer.convert_tokens_to_ids("yes")
        self._no = self.tokenizer.convert_tokens_to_ids("no")
        self._prefix = self.tokenizer.encode(PREFIX, add_special_tokens=False)
        self._suffix = self.tokenizer.encode(SUFFIX, add_special_tokens=False)

    def _inputs(self, pairs: list[str]):
        room = MAX_TOKENS - len(self._prefix) - len(self._suffix)
        ids = self.tokenizer(pairs, add_special_tokens=False, truncation=True, max_length=room)[
            "input_ids"
        ]
        ids = [self._prefix + one + self._suffix for one in ids]
        padded = self.tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt")
        return {key: value.to(self.device) for key, value in padded.items()}

    def score(self, query: str, passages: list[str], batch_size: int = 16) -> list[float]:
        """Probability that each passage answers the query."""
        torch = self._torch
        scores: list[float] = []
        for start in range(0, len(passages), batch_size):
            pairs = [
                f"<Instruct>: {INSTRUCTION}\n<Query>: {query}\n<Document>: {passage}"
                for passage in passages[start : start + batch_size]
            ]
            with torch.no_grad():
                logits = self.model(**self._inputs(pairs)).logits[:, -1, :]
            yes_no = torch.stack([logits[:, self._no], logits[:, self._yes]], dim=1)
            scores += torch.log_softmax(yes_no.float(), dim=1)[:, 1].exp().tolist()
        return scores

    def rerank(self, query: str, chunks: list, top_n: int | None = None) -> list:
        """The chunks (store.Chunk) best first, scored on the same text the index uses."""
        passages = [embedding_text(asdict(c)) for c in chunks]
        scores = self.score(query, passages)
        order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
        return [chunks[i] for i in order][:top_n]


class CrossEncoderReranker(Reranker):
    """A sequence-classification model that scores a (question, passage) pair directly,
    such as ms-marco-MiniLM or the Granite reranker."""

    def __init__(self, repo: str, device: str | None = None) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(repo, device=device, max_length=512)

    def score(self, query: str, passages: list[str], batch_size: int = 16) -> list[float]:
        pairs = [(query, passage) for passage in passages]
        return self.model.predict(pairs, batch_size=batch_size, show_progress_bar=False).tolist()


def load_reranker(repo: str = RERANKER_REPO) -> Reranker:
    return Reranker(repo) if "qwen3-reranker" in repo.lower() else CrossEncoderReranker(repo)
