"""Turns text into dense vectors. To try another model, change EMBEDDER_REPO (or replace
this class with anything that has the same four methods)."""

from config import (
    EMBEDDER_REPO,
    EMBEDDER_REVISION,
    MAX_TOKENS,
    QUERY_PREFIX,
    TRUST_REMOTE_CODE,
)


class Embedder:
    """A sentence-transformers model. Pooling, normalisation and the query prompt come
    from the model's own configuration. QUERY_PREFIX covers models that need a prefix
    but do not declare one (bge)."""

    def __init__(self, repo: str = EMBEDDER_REPO, device: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        if TRUST_REMOTE_CODE and not EMBEDDER_REVISION:
            raise ValueError("TRUST_REMOTE_CODE needs EMBEDDER_REVISION (the commit you read)")
        self.model = SentenceTransformer(
            repo, device=device, revision=EMBEDDER_REVISION, trust_remote_code=TRUST_REMOTE_CODE
        )
        # These keep the precision they load in: EmbeddingGemma does not support fp16 (see its
        # model card), and Jasper returns NaN vectors in fp16.
        keeps_precision = any(name in repo.lower() for name in ("embeddinggemma", "jasper"))
        if self.model.device.type == "cuda" and not keeps_precision:
            self.model.half()
        self.model.max_seq_length = MAX_TOKENS
        self._prefix = QUERY_PREFIX

    def count_tokens(self, text: str) -> int:
        """Content tokens, without special tokens."""
        return len(self.model.tokenizer.encode(text, add_special_tokens=False))

    def embed_passages(self, texts: list[str], batch_size: int = 32):
        # Some models (EmbeddingGemma) declare a prompt for passages as well as for queries.
        prompt = {"prompt_name": "document"} if self.model.prompts.get("document") else {}
        return self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            **prompt,
        )

    def embed_query(self, query: str):
        prompt = {"prompt_name": "query"} if self.model.prompts.get("query") else {}
        if self._prefix:
            prompt = {"prompt": self._prefix}
        return self.model.encode([query], normalize_embeddings=True, **prompt)[0]
