import numpy as np
from scipy import sparse

from .common import keep_top_k


class ItemKNN:

    def __init__(self, neighbours: int = 80):
        self.neighbours = neighbours
        self.similarity: sparse.csr_matrix | None = None

    def fit(self, interactions: sparse.csr_matrix) -> "ItemKNN":
        x = interactions.astype(np.float32).tocsr().copy()
        x.data[:] = 1.0
        norms = np.sqrt(np.asarray(x.power(2).sum(axis=0)).ravel())
        inv_norms = np.divide(1.0, norms, out=np.zeros_like(norms), where=norms > 0)
        similarity = (x.T @ x).tocsr().astype(np.float32)
        similarity.setdiag(0.0)
        similarity.eliminate_zeros()
        similarity = sparse.diags(inv_norms) @ similarity @ sparse.diags(inv_norms)
        self.similarity = keep_top_k(similarity, self.neighbours)
        return self

    def score(self, history: sparse.csr_matrix) -> np.ndarray:
        return (history.astype(np.float32) @ self.similarity).toarray()
