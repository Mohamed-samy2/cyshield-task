"""Turns text into dense vectors. To try another model, change EMBEDDER_REPO (or replace
this class with anything that has the same four methods)."""

from config import EMBEDDER_REPO, MAX_TOKENS, QUERY_PREFIX


class Embedder:
    """A sentence-transformers model. Pooling, normalisation and the query prompt come
    from the model's own configuration. QUERY_PREFIX covers models that need a prefix
    but do not declare one (bge)."""

    def __init__(self, repo: str = EMBEDDER_REPO, device: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(repo, device=device)
        if self.model.device.type == "cuda":
            self.model.half()
        self.model.max_seq_length = MAX_TOKENS
        self._prefix = QUERY_PREFIX

    def count_tokens(self, text: str) -> int:
        """Content tokens, without special tokens."""
        return len(self.model.tokenizer.encode(text, add_special_tokens=False))

    def embed_passages(self, texts: list[str], batch_size: int = 32):
        return self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
        )

    def embed_query(self, query: str):
        prompt = {"prompt_name": "query"} if self.model.prompts.get("query") else {}
        if self._prefix:
            prompt = {"prompt": self._prefix}
        return self.model.encode([query], normalize_embeddings=True, **prompt)[0]
