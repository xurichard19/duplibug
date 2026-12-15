from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import numpy as np

model_name = "sentence-transformers/all-MiniLM-L6-v2"
index = Path("data/index")


@lru_cache(maxsize=1)
def encoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def load_embeddings(ids, texts):
    # rebuild if the text, model or row order changed
    key = sha256((model_name + "\0" + "\0".join(texts)).encode()).hexdigest()
    cache = index / "text.sha256"
    rows = index / "issue_ids.npy"
    vectors = index / "embeddings.npy"
    if cache.exists() and rows.exists() and vectors.exists():
        if cache.read_text() == key and np.array_equal(ids, np.load(rows)):
            return np.load(vectors)

    embeddings = encoder().encode(texts, normalize_embeddings=True, show_progress_bar=True)
    index.mkdir(parents=True, exist_ok=True)
    cache.unlink(missing_ok=True)
    np.save(vectors, embeddings)
    np.save(rows, ids)
    cache.write_text(key)
    return embeddings


def score(embeddings, query, end):
    return embeddings[:end] @ embeddings[query]
