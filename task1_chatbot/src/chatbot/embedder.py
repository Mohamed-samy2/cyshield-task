"""The embedding model on ONNX Runtime: CLS pooling and L2 normalisation."""

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from chatbot.config import EMBEDDER_DIR, MAX_TOKENS, QUERY_PREFIX


class Embedder:
    def __init__(self) -> None:
        tokenizer_path = str(EMBEDDER_DIR / "tokenizer.json")
        self._tokenizer = Tokenizer.from_file(tokenizer_path)
        self._tokenizer.enable_truncation(MAX_TOKENS)
        self._tokenizer.enable_padding()
        self._counter = Tokenizer.from_file(tokenizer_path)
        self._counter.no_truncation()
        self._counter.no_padding()
        self._session = ort.InferenceSession(
            str(EMBEDDER_DIR / "onnx" / "model.onnx"), providers=["CPUExecutionProvider"]
        )
        self._inputs = {i.name for i in self._session.get_inputs()}

    def count_tokens(self, text: str) -> int:
        """Content tokens, without the [CLS]/[SEP] markers."""
        return len(self._counter.encode(text, add_special_tokens=False).ids)

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        # Batch texts of similar length together to avoid wasted padding.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out: np.ndarray | None = None
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            vectors = self._run([texts[i] for i in idx])
            if out is None:
                out = np.empty((len(texts), vectors.shape[1]), dtype=np.float32)
            out[idx] = vectors
        return out if out is not None else np.empty((0, 0), dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._run([QUERY_PREFIX + query])[0]

    def _run(self, texts: list[str]) -> np.ndarray:
        encoded = self._tokenizer.encode_batch(texts)
        feed = {
            "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in encoded], dtype=np.int64),
        }
        hidden = self._session.run(None, {k: v for k, v in feed.items() if k in self._inputs})[0]
        cls = hidden[:, 0]
        return cls / np.linalg.norm(cls, axis=1, keepdims=True)
