"""Embedding model (BAAI/bge-base-en-v1.5, 768-d, runs locally via ONNX)."""
from functools import lru_cache

import numpy as np

MODEL = 'BAAI/bge-base-en-v1.5'
DIM = 768
# bge models expect this instruction in front of search queries (not in front of documents)
QUERY_PREFIX = 'Represent this sentence for searching relevant passages: '


@lru_cache(maxsize=1)
def _model():
    from fastembed import TextEmbedding
    return TextEmbedding(MODEL)


def embed_docs(texts, batch_size=32):
    return np.array(list(_model().embed(list(texts), batch_size=batch_size)), dtype=np.float32)


def embed_query(text):
    return np.array(list(_model().embed([QUERY_PREFIX + text]))[0], dtype=np.float32)
