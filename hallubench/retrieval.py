from typing import List, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class TfidfRetriever:
    def __init__(self, max_features: int = 5000, ngram_range=(1,2)):
        self.vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
        self.matrix = None
        self.texts: List[str] = []

    def fit(self, texts: List[str]):
        self.texts = [t if isinstance(t, str) else str(t) for t in texts]
        self.matrix = self.vectorizer.fit_transform(self.texts)
        return self

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[int, float, str]]:
        if self.matrix is None:
            return []
        qv = self.vectorizer.transform([query])
        sims = cosine_similarity(qv, self.matrix).ravel()
        idx = np.argsort(-sims)[:top_k]
        return [(int(i), float(sims[i]), self.texts[i]) for i in idx]
