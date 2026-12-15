import numpy as np
from sklearn.feature_extraction.text import CountVectorizer


class BM25:
    def __init__(self, texts):
        # keep numbers and underscores in error codes
        vectorizer = CountVectorizer(token_pattern=r"(?u)\b\w+\b")
        self.vectorizer = vectorizer
        counts = vectorizer.fit_transform(texts)
        self.lengths = np.asarray(counts.sum(axis=1)).ravel()
        self.counts = counts.tocsc()

    def score(self, query, end, k1=1.5, b=0.75):
        return self.score_terms(self.counts.getrow(query).indices, end, k1, b)

    def score_text(self, text, end):
        return self.score_terms(self.vectorizer.transform([text]).indices, end)

    def score_terms(self, terms, end, k1=1.5, b=0.75):
        # each query term contributes once. only earlier rows count toward idf
        matches = self.counts[:, terms][:end].tocoo()
        if not matches.nnz:
            return np.zeros(end)

        df = np.bincount(matches.col)
        idf = np.log1p((end - df + 0.5) / (df + 0.5))
        lengths = self.lengths[:end]
        norm = k1 * (1 - b + b * lengths / lengths.mean())
        tf = matches.data
        weights = idf[matches.col] * tf * (k1 + 1) / (tf + norm[matches.row])
        return np.bincount(matches.row, weights=weights, minlength=end)
